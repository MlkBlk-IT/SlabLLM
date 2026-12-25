// SlabLLM v3.9: GEMV on raw GGUF rows with the float order of the repacked 8x8 kernels.
//
// The repacked kernels do, for 8 weight rows at a time and for each block: exact integer sums, then one
// FMA per row (plus one for the mins of the K quants). The integer part does not depend on the layout,
// so doing the same FMAs in the same order on the raw rows gives the same bits, without repacking.

#include "slab-raw.h"

#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"

#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define SLAB_RAW_AVX2 1

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define SLAB_RAW_VNNI 1
#define slab_dpbusd _mm256_dpbusd_epi32
#define slab_dpwssd _mm256_dpwssd_epi32
#if defined(__AVX512BW__) && defined(__AVX512DQ__)
#define SLAB_RAW_VNNI512 1
#endif
#elif defined(__AVXVNNI__)
#define SLAB_RAW_VNNI 1
#define slab_dpbusd _mm256_dpbusd_avx_epi32
#define slab_dpwssd _mm256_dpwssd_avx_epi32
#endif
#endif

#define SLAB_RAW_MAX_BLOCKS 512 // of 32 weights
#define SLAB_RAW_BATCH      16  // activation rows per pass over the weights

#if defined(SLAB_RAW_AVX2)

// one int32 sum per vector, in order
static inline __m256i reduce8(const __m256i * v) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

// The 8 raw rows are 8 memory streams; walking the next group linearly keeps DRAM reads sequential.
static inline void prefetch_next(const uint8_t * next, const uint8_t * end, size_t off, size_t len) {
    for (size_t i = 0; i < len; i += 64) {
        if (next + off + i < end) {
            _mm_prefetch((const char *) (next + off + i), _MM_HINT_T0);
        }
    }
}

// 8 rows x 8 mins (low half of each input) -> 4 vectors of int16 pairs, one pair per row
static inline void transpose_mins(const __m128i * m, __m256i * out) {
    const __m128i a = _mm_unpacklo_epi16(m[0], m[1]);
    const __m128i b = _mm_unpacklo_epi16(m[2], m[3]);
    const __m128i c = _mm_unpacklo_epi16(m[4], m[5]);
    const __m128i d = _mm_unpacklo_epi16(m[6], m[7]);
    const __m128i ab0 = _mm_unpacklo_epi32(a, b), ab1 = _mm_unpackhi_epi32(a, b);
    const __m128i cd0 = _mm_unpacklo_epi32(c, d), cd1 = _mm_unpackhi_epi32(c, d);
    out[0] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(ab0, cd0));
    out[1] = _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(ab0, cd0));
    out[2] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(ab1, cd1));
    out[3] = _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(ab1, cd1));
}

static inline __m256i mins_dot(__m128i sums, const __m256i * mins) {
    const __m256i s = _mm256_broadcastsi128_si256(sums);
    return _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(_mm256_shuffle_epi32(s, 0x00), mins[0]),
                         _mm256_madd_epi16(_mm256_shuffle_epi32(s, 0x55), mins[1])),
        _mm256_add_epi32(_mm256_madd_epi16(_mm256_shuffle_epi32(s, 0xaa), mins[2]),
                         _mm256_madd_epi16(_mm256_shuffle_epi32(s, 0xff), mins[3])));
}

// {d, dmin} of 8 rows, both as fp16 next to each other in the block
template <typename B>
static inline void load_dm(const uint8_t * x, size_t stride, int64_t k, __m256 & d, __m256 & dmin) {
    static_assert(offsetof(B, GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin) == offsetof(B, GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d) + 2, "d and dmin must be adjacent");
    int32_t v[8];
    for (int r = 0; r < 8; ++r) {
        memcpy(&v[r], (const uint8_t *) &((const B *) (x + r * stride))[k] + offsetof(B, GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d), 4);
    }
    const __m256i idx = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
                                         0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    const __m256i p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(
        _mm256_setr_epi32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]), idx), 0xd8);
    d    = _mm256_cvtph_ps(_mm256_castsi256_si128(p));
    dmin = _mm256_cvtph_ps(_mm256_extracti128_si256(p, 1));
}

#if defined(SLAB_RAW_VNNI512)

// per 128-bit lane: {sum a, sum b, sum c, sum d}
static inline __m512i quad512(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
}

// sum of the 16 int32 of each of the 8 vectors, in order
static inline __m256i reduce8_512(const __m512i * v) {
    const __m512i lo = quad512(v[0], v[1], v[2], v[3]);
    const __m512i hi = quad512(v[4], v[5], v[6], v[7]);
    const __m512i s  = _mm512_add_epi32(_mm512_shuffle_i64x2(lo, hi, 0x88), _mm512_shuffle_i64x2(lo, hi, 0xdd));
    // lanes: lo, lo, hi, hi
    return _mm256_add_epi32(_mm512_castsi512_si256(_mm512_shuffle_i64x2(s, s, 0x08)),
                            _mm512_castsi512_si256(_mm512_shuffle_i64x2(s, s, 0x0d)));
}

template <bool ONE>
static void gemv_q4_K_512(int64_t n, const uint8_t * w, size_t stride, int64_t r0, int64_t r1,
                          const void * const * ys, float * const * ss, int n_y, bool prefetch) {
    const int     ny = ONE ? 1 : n_y;
    const int64_t nb = n / QK_K;
    const __m512i m4 = _mm512_set1_epi8(15);
    const __m512i sh = _mm512_setr_epi64(0, 0, 0, 0, 4, 4, 4, 4);
    // scales in the lane order of the packs below: subs 0,2 | 0,2 | 1,3 | 1,3, then the same + 4
    const __m512i idx0 = _mm512_setr_epi32(
        (int) 0xff00ff00, (int) 0xff00ff00, (int) 0xff02ff02, (int) 0xff02ff02,
        (int) 0xff00ff00, (int) 0xff00ff00, (int) 0xff02ff02, (int) 0xff02ff02,
        (int) 0xff01ff01, (int) 0xff01ff01, (int) 0xff03ff03, (int) 0xff03ff03,
        (int) 0xff01ff01, (int) 0xff01ff01, (int) 0xff03ff03, (int) 0xff03ff03);
    const __m512i idx1 = _mm512_add_epi32(idx0, _mm512_set1_epi32(0x00040004));
    const uint8_t * end = w + r1 * stride;

    for (int64_t row = r0; row < r1; row += 8) {
        const uint8_t * x = w + row * stride;
        const bool pf = prefetch && row + 8 < r1;
        __m256 acc[SLAB_RAW_BATCH], acc_min[SLAB_RAW_BATCH];
        for (int y = 0; y < ny; ++y) {
            acc[y] = acc_min[y] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k < nb; ++k) {
            if (pf) {
                prefetch_next(x + 8 * stride, end, k * 8 * sizeof(block_q4_K), 8 * sizeof(block_q4_K));
            }
            __m512i tmp[ONE ? 1 : SLAB_RAW_BATCH][8];
            __m128i mins8[8];
            for (int r = 0; r < 8; ++r) {
                const block_q4_K & b = ((const block_q4_K *) (x + r * stride))[k];
                uint32_t u[3];
                memcpy(u, b.scales, 12);
                const uint32_t s0 = u[0] & 0x3f3f3f3f;
                const uint32_t s1 = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
                const uint32_t n0 = u[1] & 0x3f3f3f3f;
                const uint32_t n1 = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
                mins8[r] = _mm_cvtsi64_si128((int64_t) (((uint64_t) n1 << 32) | n0));
                const __m512i sc  = _mm512_set1_epi64((int64_t) (((uint64_t) s1 << 32) | s0));
                const __m512i sv0 = _mm512_shuffle_epi8(sc, idx0);
                const __m512i sv1 = _mm512_shuffle_epi8(sc, idx1);
                const auto load = [&](int g) {
                    const __m512i raw = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (b.qs + 32 * g)));
                    return _mm512_and_si512(_mm512_srlv_epi64(raw, sh), m4);
                };
                const __m512i q0 = load(0), q1 = load(1), q2 = load(2), q3 = load(3);
                for (int y = 0; y < ny; ++y) {
                    const int8_t * a = ((const block_q8_K *) ys[y])[k].qs;
                    const __m512i z  = _mm512_setzero_si512();
                    const __m512i d0 = _mm512_dpbusd_epi32(z, q0, _mm512_loadu_si512(a));
                    const __m512i d1 = _mm512_dpbusd_epi32(z, q1, _mm512_loadu_si512(a + 64));
                    const __m512i d2 = _mm512_dpbusd_epi32(z, q2, _mm512_loadu_si512(a + 128));
                    const __m512i d3 = _mm512_dpbusd_epi32(z, q3, _mm512_loadu_si512(a + 192));
                    tmp[y][r] = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(z,
                        _mm512_packs_epi32(d0, d1), sv0), _mm512_packs_epi32(d2, d3), sv1);
                }
            }
            __m256i mins[4];
            transpose_mins(mins8, mins);
            __m256 d, dmin;
            load_dm<block_q4_K>(x, stride, k, d, dmin);
            for (int y = 0; y < ny; ++y) {
                const block_q8_K & a = ((const block_q8_K *) ys[y])[k];
                const __m256  ad = _mm256_set1_ps(a.d);
                const __m128i bs = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *) a.bsums),
                                                  _mm_loadu_si128((const __m128i *) (a.bsums + 8)));
                acc[y]     = _mm256_fmadd_ps(_mm256_cvtepi32_ps(reduce8_512(tmp[y])), _mm256_mul_ps(d, ad), acc[y]);
                acc_min[y] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mins_dot(bs, mins)), _mm256_mul_ps(dmin, ad), acc_min[y]);
            }
        }
        for (int y = 0; y < ny; ++y) {
            _mm256_storeu_ps(ss[y] + row, _mm256_sub_ps(acc[y], acc_min[y]));
        }
    }
}

#endif

static void gemv_q4_K(int64_t n, const uint8_t * w, size_t stride, int64_t r0, int64_t r1,
                      const void * const * ys, float * const * ss, int ny, bool prefetch) {
    const int64_t nb  = n / QK_K;
    const __m256i m4  = _mm256_set1_epi8(15);
    const uint8_t * end = w + r1 * stride;

    for (int64_t row = r0; row < r1; row += 8) {
        const uint8_t * x = w + row * stride;
        __m256 acc[SLAB_RAW_BATCH], acc_min[SLAB_RAW_BATCH];
        for (int y = 0; y < ny; ++y) {
            acc[y] = acc_min[y] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k < nb; ++k) {
            if (prefetch) {
                prefetch_next(x + 8 * stride, end, k * 8 * sizeof(block_q4_K), 8 * sizeof(block_q4_K));
            }
            __m256i tmp[SLAB_RAW_BATCH][8];
            __m128i mins8[8];
            for (int r = 0; r < 8; ++r) {
                const block_q4_K & b = ((const block_q4_K *) (x + r * stride))[k];
                uint32_t u[3];
                memcpy(u, b.scales, 12);
                const uint32_t s0 = u[0] & 0x3f3f3f3f;
                const uint32_t s1 = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
                const uint32_t n0 = u[1] & 0x3f3f3f3f;
                const uint32_t n1 = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
                mins8[r] = _mm_cvtsi64_si128((int64_t) (((uint64_t) n1 << 32) | n0));
                const __m256i sc = _mm256_set1_epi64x((int64_t) (((uint64_t) s1 << 32) | s0));

                __m256i q[8];
                for (int g = 0; g < 4; ++g) {
                    const __m256i raw = _mm256_loadu_si256((const __m256i *) (b.qs + 32 * g));
                    q[2 * g]     = _mm256_and_si256(raw, m4);
                    q[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                }
#if defined(SLAB_RAW_VNNI)
                // sub-block pair p: 4 x scale[2p], 4 x scale[2p+1] in each lane, as packs_epi32 orders them
                __m256i sv[4];
                const __m256i sel = _mm256_set1_epi64x((int64_t) 0xff00ff00ff00ff00ULL);
                const __m256i hi  = _mm256_setr_epi32(0, 0, 0x00010001, 0x00010001, 0, 0, 0x00010001, 0x00010001);
                for (int p = 0; p < 4; ++p) {
                    const __m256i ctl = _mm256_or_si256(sel, _mm256_add_epi8(hi, _mm256_set1_epi16((short) (2 * p))));
                    sv[p] = _mm256_shuffle_epi8(sc, ctl);
                }
#else
                __m256i sv[8];
                const __m128i sc16 = _mm_cvtepu8_epi16(_mm256_castsi256_si128(sc));
                alignas(16) int16_t s16[8];
                _mm_store_si128((__m128i *) s16, sc16);
                for (int j = 0; j < 8; ++j) {
                    sv[j] = _mm256_set1_epi16(s16[j]);
                }
#endif
                for (int y = 0; y < ny; ++y) {
                    const __m256i * a = (const __m256i *) ((const block_q8_K *) ys[y])[k].qs;
                    __m256i sum = _mm256_setzero_si256();
#if defined(SLAB_RAW_VNNI)
                    const __m256i z = _mm256_setzero_si256();
                    for (int p = 0; p < 4; ++p) {
                        const __m256i d0 = slab_dpbusd(z, q[2 * p],     _mm256_loadu_si256(a + 2 * p));
                        const __m256i d1 = slab_dpbusd(z, q[2 * p + 1], _mm256_loadu_si256(a + 2 * p + 1));
                        sum = slab_dpwssd(sum, _mm256_packs_epi32(d0, d1), sv[p]); // |d| <= 4*15*128, no saturation
                    }
#else
                    for (int j = 0; j < 8; ++j) {
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(q[j], _mm256_loadu_si256(a + j)), sv[j]));
                    }
#endif
                    tmp[y][r] = sum;
                }
            }
            __m256i mins[4];
            transpose_mins(mins8, mins);
            __m256 d, dmin;
            load_dm<block_q4_K>(x, stride, k, d, dmin);
            for (int y = 0; y < ny; ++y) {
                const block_q8_K & a = ((const block_q8_K *) ys[y])[k];
                const __m256  ad = _mm256_set1_ps(a.d);
                const __m128i bs = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *) a.bsums),
                                                  _mm_loadu_si128((const __m128i *) (a.bsums + 8)));
                acc[y]     = _mm256_fmadd_ps(_mm256_cvtepi32_ps(reduce8(tmp[y])), _mm256_mul_ps(d, ad), acc[y]);
                acc_min[y] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mins_dot(bs, mins)), _mm256_mul_ps(dmin, ad), acc_min[y]);
            }
        }
        for (int y = 0; y < ny; ++y) {
            _mm256_storeu_ps(ss[y] + row, _mm256_sub_ps(acc[y], acc_min[y]));
        }
    }
}

static void gemv_q2_K(int64_t n, const uint8_t * w, size_t stride, int64_t r0, int64_t r1,
                      const void * const * ys, float * const * ss, int ny, bool prefetch) {
    const int64_t nb  = n / QK_K;
    const __m256i m2  = _mm256_set1_epi8(3);
    const __m128i m4  = _mm_set1_epi8(15);
    const uint8_t * end = w + r1 * stride;

    for (int64_t row = r0; row < r1; row += 8) {
        const uint8_t * x = w + row * stride;
        __m256 acc[SLAB_RAW_BATCH], acc_min[SLAB_RAW_BATCH];
        for (int y = 0; y < ny; ++y) {
            acc[y] = acc_min[y] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k < nb; ++k) {
            if (prefetch) {
                prefetch_next(x + 8 * stride, end, k * 8 * sizeof(block_q2_K), 8 * sizeof(block_q2_K));
            }
            __m256i tmp[SLAB_RAW_BATCH][8];
            __m128i mins_lo[8], mins_hi[8];
            for (int r = 0; r < 8; ++r) {
                const block_q2_K & b = ((const block_q2_K *) (x + r * stride))[k];
                const __m128i sm = _mm_loadu_si128((const __m128i *) b.scales);
                const __m128i mn = _mm_and_si128(_mm_srli_epi16(sm, 4), m4);
                mins_lo[r] = mn;
                mins_hi[r] = _mm_srli_si128(mn, 8);
                alignas(16) uint8_t sc[16];
                _mm_store_si128((__m128i *) sc, _mm_and_si128(sm, m4));

                __m256i q[8], sv[8];
                for (int j = 0; j < 8; ++j) {
                    const __m256i raw = _mm256_loadu_si256((const __m256i *) (b.qs + 32 * (j / 4)));
                    q[j]  = _mm256_and_si256(_mm256_srl_epi16(raw, _mm_cvtsi32_si128(2 * (j % 4))), m2);
                    sv[j] = _mm256_setr_m128i(_mm_set1_epi16(sc[2 * j]), _mm_set1_epi16(sc[2 * j + 1]));
                }
                for (int y = 0; y < ny; ++y) {
                    const __m256i * a = (const __m256i *) ((const block_q8_K *) ys[y])[k].qs;
                    __m256i sum = _mm256_setzero_si256();
                    for (int j = 0; j < 8; ++j) {
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(q[j], _mm256_loadu_si256(a + j)), sv[j]));
                    }
                    tmp[y][r] = sum;
                }
            }
            __m256i m_lo[4], m_hi[4];
            transpose_mins(mins_lo, m_lo);
            transpose_mins(mins_hi, m_hi);
            __m256 d, dmin;
            load_dm<block_q2_K>(x, stride, k, d, dmin);
            for (int y = 0; y < ny; ++y) {
                const block_q8_K & a = ((const block_q8_K *) ys[y])[k];
                const __m256  ad = _mm256_set1_ps(a.d);
                const __m256i im = _mm256_add_epi32(
                    mins_dot(_mm_loadu_si128((const __m128i *) a.bsums), m_lo),
                    mins_dot(_mm_loadu_si128((const __m128i *) (a.bsums + 8)), m_hi));
                acc[y]     = _mm256_fmadd_ps(_mm256_cvtepi32_ps(reduce8(tmp[y])), _mm256_mul_ps(d, ad), acc[y]);
                acc_min[y] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(im), _mm256_mul_ps(dmin, ad), acc_min[y]);
            }
        }
        for (int y = 0; y < ny; ++y) {
            _mm256_storeu_ps(ss[y] + row, _mm256_sub_ps(acc[y], acc_min[y]));
        }
    }
}

template <typename B>
static inline __m256 load_d(const uint8_t * x, size_t stride, int64_t k) {
    int16_t v[8];
    for (int r = 0; r < 8; ++r) {
        memcpy(&v[r], &((const B *) (x + r * stride))[k].d, 2);
    }
    return _mm256_cvtph_ps(_mm_setr_epi16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]));
}

template <>
inline __m256 load_d<block_mxfp4>(const uint8_t * x, size_t stride, int64_t k) {
    uint8_t v[8];
    for (int r = 0; r < 8; ++r) {
        v[r] = ((const block_mxfp4 *) (x + r * stride))[k].e;
    }
    // same as GGML_E8M0_TO_FP32_HALF
    const __m256i e = _mm256_setr_epi32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i denorm = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, denorm, _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e)));
}

// blocks of 32 4-bit weights with one scale and Q8_0 activations
template <typename B>
static void gemv_b32(int64_t n, const uint8_t * w, size_t stride, int64_t r0, int64_t r1,
                     const void * const * ys, float * const * ss, int ny, bool prefetch, const int8_t * values) {
    const int64_t nb  = n / 32;
    const uint8_t * end = w + r1 * stride;

#if defined(SLAB_RAW_VNNI)
    // dpbusd wants unsigned weights: shift them by -min, then take off (-min) * sum(activations)
    int off = 0;
    for (int i = 0; i < 16; ++i) {
        off = values[i] < -off ? -values[i] : off;
    }
    uint8_t lut8[16];
    for (int i = 0; i < 16; ++i) {
        lut8[i] = (uint8_t) (values[i] + off);
    }
    int32_t fix[SLAB_RAW_BATCH][SLAB_RAW_MAX_BLOCKS];
    for (int y = 0; y < ny; ++y) {
        const block_q8_0 * a = (const block_q8_0 *) ys[y];
        for (int64_t k = 0; k < nb; ++k) {
            const __m256i t = slab_dpbusd(_mm256_setzero_si256(), _mm256_set1_epi8((char) off),
                                          _mm256_loadu_si256((const __m256i *) a[k].qs));
            __m128i h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
            h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1));
            fix[y][k] = _mm_cvtsi128_si32(h);
        }
    }
#else
    const int8_t * lut8 = values;
#endif
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) lut8));

    for (int64_t row = r0; row < r1; row += 8) {
        const uint8_t * x = w + row * stride;
        __m256 acc[SLAB_RAW_BATCH];
        for (int y = 0; y < ny; ++y) {
            acc[y] = _mm256_setzero_ps();
        }
        for (int64_t k = 0; k < nb; ++k) {
            if (prefetch) {
                prefetch_next(x + 8 * stride, end, k * 8 * sizeof(B), 8 * sizeof(B));
            }
#if defined(SLAB_RAW_VNNI512)
            __m512i q[4]; // rows r and r + 4
            for (int r = 0; r < 4; ++r) {
                const __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(
                    _mm_loadu_si128((const __m128i *) ((const B *) (x + r * stride))[k].qs)),
                    _mm_loadu_si128((const __m128i *) ((const B *) (x + (r + 4) * stride))[k].qs), 1);
                const __m512i raw2 = _mm512_castsi256_si512(raw);
                const __m512i nib = _mm512_and_si512(_mm512_srlv_epi64(_mm512_shuffle_i64x2(raw2, raw2, 0x50),
                    _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4)), _mm512_set1_epi8(15));
                q[r] = _mm512_shuffle_epi8(_mm512_broadcast_i64x4(lut), nib);
            }
#else
            const __m256i m4 = _mm256_set1_epi8(15);
            __m256i q[8];
            for (int r = 0; r < 8; ++r) {
                const __m128i raw = _mm_loadu_si128((const __m128i *) ((const B *) (x + r * stride))[k].qs);
                const __m256i nib = _mm256_and_si256(_mm256_setr_m128i(raw, _mm_srli_epi16(raw, 4)), m4);
                q[r] = _mm256_shuffle_epi8(lut, nib);
            }
#endif
            const __m256 d = load_d<B>(x, stride, k);
            for (int y = 0; y < ny; ++y) {
                const block_q8_0 & a = ((const block_q8_0 *) ys[y])[k];
                const __m256i av = _mm256_loadu_si256((const __m256i *) a.qs);
#if defined(SLAB_RAW_VNNI512)
                const __m512i av2 = _mm512_broadcast_i64x4(av);
                const __m512i z   = _mm512_setzero_si512();
                const __m512i t   = quad512(_mm512_dpbusd_epi32(z, q[0], av2), _mm512_dpbusd_epi32(z, q[1], av2),
                                            _mm512_dpbusd_epi32(z, q[2], av2), _mm512_dpbusd_epi32(z, q[3], av2));
                __m256i sum = _mm256_add_epi32(_mm512_castsi512_si256(_mm512_shuffle_i64x2(t, t, 0x08)),
                                               _mm512_castsi512_si256(_mm512_shuffle_i64x2(t, t, 0x0d)));
#else
                __m256i t[8];
                for (int r = 0; r < 8; ++r) {
#if defined(SLAB_RAW_VNNI)
                    t[r] = slab_dpbusd(_mm256_setzero_si256(), q[r], av);
#else
                    t[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q[r]), _mm256_sign_epi8(av, q[r])),
                                             _mm256_set1_epi16(1));
#endif
                }
                __m256i sum = reduce8(t);
#endif
#if defined(SLAB_RAW_VNNI)
                sum = _mm256_sub_epi32(sum, _mm256_set1_epi32(fix[y][k]));
#endif
                const __m256 ad = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(a.d));
                acc[y] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(d, ad), acc[y]);
            }
        }
        for (int y = 0; y < ny; ++y) {
            _mm256_storeu_ps(ss[y] + row, acc[y]);
        }
    }
}

#endif // SLAB_RAW_AVX2

bool ggml_slab_raw_type_supported(enum ggml_type type, int64_t n, int64_t nrows) {
#if defined(SLAB_RAW_AVX2)
    if (nrows % 8 != 0) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q2_K:
            return n % QK_K == 0;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
            return n % 32 == 0 && n / 32 <= SLAB_RAW_MAX_BLOCKS;
        default:
            return false;
    }
#else
    GGML_UNUSED(type);
    GGML_UNUSED(n);
    GGML_UNUSED(nrows);
    return false;
#endif
}

void ggml_slab_raw_gemv(enum ggml_type type, int64_t n, const void * w, size_t stride, int64_t r0, int64_t r1,
                        const void * const * ys, float * const * ss, int ny) {
#if defined(SLAB_RAW_AVX2)
    static const int8_t values_q4_0[16] = { -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7 };
    const uint8_t * x = (const uint8_t *) w;
    for (int i = 0; i < ny; i += SLAB_RAW_BATCH) {
        const int  m  = ny - i < SLAB_RAW_BATCH ? ny - i : SLAB_RAW_BATCH;
        const bool pf = i == 0;
        switch (type) {
            case GGML_TYPE_Q4_K:
#if defined(SLAB_RAW_VNNI512)
                if (m == 1) {
                    gemv_q4_K_512<true>(n, x, stride, r0, r1, ys + i, ss + i, m, pf);
                } else {
                    gemv_q4_K_512<false>(n, x, stride, r0, r1, ys + i, ss + i, m, pf);
                }
#else
                gemv_q4_K(n, x, stride, r0, r1, ys + i, ss + i, m, pf);
#endif
                break;
            case GGML_TYPE_Q2_K:   gemv_q2_K(n, x, stride, r0, r1, ys + i, ss + i, m, pf); break;
            case GGML_TYPE_Q4_0:   gemv_b32<block_q4_0>  (n, x, stride, r0, r1, ys + i, ss + i, m, pf, values_q4_0);   break;
            case GGML_TYPE_IQ4_NL: gemv_b32<block_iq4_nl>(n, x, stride, r0, r1, ys + i, ss + i, m, pf, kvalues_iq4nl); break;
            case GGML_TYPE_MXFP4:  gemv_b32<block_mxfp4> (n, x, stride, r0, r1, ys + i, ss + i, m, pf, kvalues_mxfp4); break;
            default: GGML_ABORT("unsupported type");
        }
    }
#else
    GGML_UNUSED(type); GGML_UNUSED(n); GGML_UNUSED(w); GGML_UNUSED(stride); GGML_UNUSED(r0);
    GGML_UNUSED(r1); GGML_UNUSED(ys); GGML_UNUSED(ss); GGML_UNUSED(ny);
#endif
}

void ggml_slab_raw_compute_expert(const struct ggml_compute_params * params, struct ggml_tensor * dst,
                                  const void * src0_cur, int64_t nr1, const void * wdata,
                                  size_t nbw1, size_t nbw2, const void * mmid_rows) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t * rows = (const int32_t *) mmid_rows; // {id, i12} pairs

    const int64_t ng = src0->ne[1] / 8;
    const int64_t r0 = params->ith * ng / params->nth * 8;
    const int64_t r1 = (params->ith + 1) * ng / params->nth * 8;
    if (r0 >= r1) {
        return;
    }
    const void * ys[64];
    float      * ss[64];
    for (int64_t i = 0; i < nr1;) {
        int m = 0;
        for (; m < 64 && i < nr1; ++m, ++i) {
            const int64_t id = rows[2 * i], i12 = rows[2 * i + 1];
            ys[m] = (const char *) wdata + (id % src1->ne[1]) * nbw1 + i12 * nbw2;
            ss[m] = (float *) ((char *) dst->data + id * dst->nb[1] + i12 * dst->nb[2]);
        }
        ggml_slab_raw_gemv(src0->type, src0->ne[0], src0_cur, src0->nb[1], r0, r1, ys, ss, m);
    }
}
