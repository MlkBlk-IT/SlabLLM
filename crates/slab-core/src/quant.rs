// SlabLLM Native Quantized Math Kernels + Persistent Spin-Hybrid ThreadPool
// - x86_64: Hardware AVX-512 VNNI (_mm512_dpbusd_epi32) Q4_K x Q8_K & Q6_K x Q8_K
// - aarch64 (macOS Apple Silicon) & fallback: Portable auto-vectorized kernels
// - Supported GGUF quant types: F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_BF16: u32 = 30;

// ============================================================================
// Persistent Zero-Spawn Spin-Hybrid Worker Pool (< 1 us dispatch latency)
// ============================================================================

struct PoolShared {
    epoch: AtomicUsize,
    sleeping: AtomicUsize,
    active_workers: AtomicUsize,
    remaining: AtomicUsize,
    total_rows: AtomicUsize,
    chunk_size: AtomicUsize,
    func: AtomicUsize,
    ctx: AtomicUsize,
    shutdown: AtomicBool,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
}

struct WorkerPool {
    shared: Arc<PoolShared>,
    dispatch_mu: Mutex<()>,
    max_workers: usize,
}

static GLOBAL_POOL: OnceLock<WorkerPool> = OnceLock::new();

fn get_pool() -> &'static WorkerPool {
    GLOBAL_POOL.get_or_init(|| {
        let max_workers = 15usize; // Supports up to 16 threads total
        let shared = Arc::new(PoolShared {
            epoch: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            total_rows: AtomicUsize::new(0),
            chunk_size: AtomicUsize::new(0),
            func: AtomicUsize::new(0),
            ctx: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
        });
        for wid in 0..max_workers {
            let s = Arc::clone(&shared);
            thread::Builder::new()
                .name(format!("slab-w{}", wid))
                .spawn(move || {
                    let mut my_epoch = 0usize;
                    loop {
                        let mut cur = s.epoch.load(Ordering::Acquire);
                        if cur == my_epoch {
                            for _ in 0..12000 {
                                std::hint::spin_loop();
                                cur = s.epoch.load(Ordering::Acquire);
                                if cur != my_epoch {
                                    break;
                                }
                            }
                        }
                        if cur == my_epoch {
                            let mut g = s.wake_mu.lock().unwrap();
                            s.sleeping.fetch_add(1, Ordering::SeqCst);
                            while s.epoch.load(Ordering::SeqCst) == my_epoch
                                && !s.shutdown.load(Ordering::Relaxed)
                            {
                                g = s.wake_cv.wait(g).unwrap();
                            }
                            s.sleeping.fetch_sub(1, Ordering::SeqCst);
                            if s.shutdown.load(Ordering::Relaxed) {
                                return;
                            }
                            cur = s.epoch.load(Ordering::Acquire);
                        }
                        my_epoch = cur;
                        let n_active = s.active_workers.load(Ordering::Relaxed);
                        if wid < n_active {
                            let chunk = s.chunk_size.load(Ordering::Relaxed);
                            let total = s.total_rows.load(Ordering::Relaxed);
                            let r0 = (wid + 1) * chunk;
                            if r0 < total {
                                let r1 = (r0 + chunk).min(total);
                                let f_ptr = s.func.load(Ordering::Relaxed);
                                let c_ptr = s.ctx.load(Ordering::Relaxed) as *const ();
                                let f: fn(*const (), usize, usize) = unsafe { core::mem::transmute(f_ptr) };
                                f(c_ptr, r0, r1);
                            }
                            s.remaining.fetch_sub(1, Ordering::Release);
                        }
                    }
                })
                .expect("Failed to spawn persistent worker thread");
        }
        WorkerPool {
            shared,
            dispatch_mu: Mutex::new(()),
            max_workers,
        }
    })
}

#[inline]
pub fn parallel_for_range<F: Fn(usize, usize) + Sync>(
    total_items: usize,
    min_per_thread: usize,
    threads: usize,
    f: F,
) {
    let nt = threads.max(1).min(total_items.max(1));
    if nt == 1 || total_items < min_per_thread {
        f(0, total_items);
        return;
    }
    let pool = get_pool();
    let _guard = pool.dispatch_mu.lock().unwrap();
    let nt = nt.min(pool.max_workers + 1);
    let chunk = (total_items + nt - 1) / nt;
    let actual_chunks = (total_items + chunk - 1) / chunk;
    if actual_chunks <= 1 {
        f(0, total_items);
        return;
    }
    let n_workers = actual_chunks - 1;

    fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), r0: usize, r1: usize) {
        let f = unsafe { &*(ctx as *const F) };
        f(r0, r1);
    }

    let s = &pool.shared;
    s.total_rows.store(total_items, Ordering::Relaxed);
    s.chunk_size.store(chunk, Ordering::Relaxed);
    s.active_workers.store(n_workers, Ordering::Relaxed);
    s.func.store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    s.ctx.store((&f as *const F) as usize, Ordering::Relaxed);
    s.remaining.store(n_workers, Ordering::Release);

    let next_epoch = s.epoch.load(Ordering::Relaxed) + 1;
    s.epoch.store(next_epoch, Ordering::SeqCst);
    if s.sleeping.load(Ordering::SeqCst) > 0 {
        let _g = s.wake_mu.lock().unwrap();
        s.wake_cv.notify_all();
    }

    f(0, chunk.min(total_items));

    while s.remaining.load(Ordering::Acquire) != 0 {
        std::hint::spin_loop();
    }
}

#[inline]
fn parallel_for_rows<F: Fn(usize, usize) + Sync>(total_rows: usize, threads: usize, f: F) {
    parallel_for_range(total_rows, 64, threads, f);
}

// ============================================================================
// Runtime Feature Detection
// ============================================================================

static HAS_AVX512_VNNI: OnceLock<bool> = OnceLock::new();

#[inline(always)]
pub fn has_avx512_vnni() -> bool {
    *HAS_AVX512_VNNI.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512vnni")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

// ============================================================================
// F16 & Q8_K Quantization
// ============================================================================

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline(always)]
fn read_f16_le(bytes: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
    pub d: f32,
}

pub fn quantize_row_q8_k(x: &[f32]) -> Vec<BlockQ8K> {
    let nb = x.len() / 256;
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let xb = &x[b * 256..(b + 1) * 256];
        let mut amax = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            out.push(BlockQ8K { qs: [0i8; 256], bsums: [0i16; 16], d: 0.0 });
            continue;
        }
        let iscale = 127.0f32 / amax;
        let d = amax / 127.0f32;
        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        for j in 0..16 {
            let mut s = 0i32;
            let base = j * 16;
            for k in 0..16 {
                let q = (xb[base + k] * iscale).round().clamp(-127.0, 127.0) as i8;
                qs[base + k] = q;
                s += q as i32;
            }
            bsums[j] = s as i16;
        }
        out.push(BlockQ8K { qs, bsums, d });
    }
    out
}

// ============================================================================
// x86_64 Hardware AVX-512 VNNI Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn hsum_epi32_512(v: __m512i) -> i32 {
    let lo256 = _mm512_castsi512_si256(v);
    let hi256 = _mm512_extracti64x4_epi64(v, 1);
    let s256 = _mm256_add_epi32(lo256, hi256);
    let lo128 = _mm256_castsi256_si128(s256);
    let hi128 = _mm256_extracti128_si256(s256, 1);
    let s128 = _mm_add_epi32(lo128, hi128);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
pub unsafe fn dot_q4_k_q8_k_vnni(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    let nb = q8.len();
    let row_ptr = row.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let mut sumf = 0.0f32;

    for b in 0..nb {
        let q8b = q8.get_unchecked(b);
        if q8b.d == 0.0 {
            continue;
        }
        let blk_ptr = row_ptr.add(b * 144);
        let blk = core::slice::from_raw_parts(blk_ptr, 144);
        let d_w = read_f16_le(blk, 0);
        let dmin_w = read_f16_le(blk, 2);
        let sc = &blk[4..16];

        let mut scales = [0i32; 8];
        let mut mins = [0i32; 8];
        for j in 0..4 {
            scales[j] = (sc[j] & 63) as i32;
            mins[j] = (sc[j + 4] & 63) as i32;
        }
        for j in 4..8 {
            scales[j] = ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)) as i32;
            mins[j] = ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as i32;
        }

        let mut sum_min = 0i32;
        for j in 0..8 {
            sum_min += mins[j] * (q8b.bsums[2 * j] as i32 + q8b.bsums[2 * j + 1] as i32);
        }

        let qs_ptr = blk_ptr.add(16);
        let q8_ptr = q8b.qs.as_ptr();
        let mut acc = zero;

        for chunk in 0..4 {
            let q32 = core::ptr::read_unaligned(qs_ptr.add(chunk * 32) as *const __m256i);
            let lo = _mm256_and_si256(q32, mask_0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_0f);
            let w512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let x512 = core::ptr::read_unaligned(q8_ptr.add(chunk * 64) as *const __m512i);
            let dot = _mm512_dpbusd_epi32(zero, w512, x512);

            let sc_lo = _mm256_set1_epi32(scales[chunk * 2]);
            let sc_hi = _mm256_set1_epi32(scales[chunk * 2 + 1]);
            let sc512 = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dot, sc512));
        }

        let sum_q = hsum_epi32_512(acc);
        sumf += (d_w * q8b.d) * (sum_q as f32) - (dmin_w * q8b.d) * (sum_min as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
pub unsafe fn dot_q6_k_q8_k_vnni(row: &[u8], q8: &[BlockQ8K]) -> f32 {
    let nb = q8.len();
    let row_ptr = row.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let zero = _mm512_setzero_si512();
    let mut sumf = 0.0f32;

    for b in 0..nb {
        let q8b = q8.get_unchecked(b);
        if q8b.d == 0.0 {
            continue;
        }
        let blk_ptr = row_ptr.add(b * 210);
        let blk = core::slice::from_raw_parts(blk_ptr, 210);
        let d_w = read_f16_le(blk, 208);

        let ql_all = blk_ptr;
        let qh_all = blk_ptr.add(128);
        let sc_all = &blk[192..208];
        let q8_ptr = q8b.qs.as_ptr();

        let mut acc = zero;
        let mut sum_minus = 0i32;

        for half in 0..2 {
            let ql0 = core::ptr::read_unaligned(ql_all.add(half * 64) as *const __m256i);
            let ql1 = core::ptr::read_unaligned(ql_all.add(half * 64 + 32) as *const __m256i);
            let qh = core::ptr::read_unaligned(qh_all.add(half * 32) as *const __m256i);

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(qh, mask_03), 4),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_03), 4),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_03), 4),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_03), 4),
            );

            let u01 = _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1);
            let u23 = _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1);
            let x01 = core::ptr::read_unaligned(q8_ptr.add(half * 128) as *const __m512i);
            let x23 = core::ptr::read_unaligned(q8_ptr.add(half * 128 + 64) as *const __m512i);

            let dot01 = _mm512_dpbusd_epi32(zero, u01, x01);
            let dot23 = _mm512_dpbusd_epi32(zero, u23, x23);

            let sc = &sc_all[half * 8..half * 8 + 8];
            let s0 = (sc[0] as i8) as i32;
            let s1 = (sc[1] as i8) as i32;
            let s2 = (sc[2] as i8) as i32;
            let s3 = (sc[3] as i8) as i32;
            let s4 = (sc[4] as i8) as i32;
            let s5 = (sc[5] as i8) as i32;
            let s6 = (sc[6] as i8) as i32;
            let s7 = (sc[7] as i8) as i32;

            let sc01 = _mm512_setr_epi32(s0, s0, s0, s0, s1, s1, s1, s1, s2, s2, s2, s2, s3, s3, s3, s3);
            let sc23 = _mm512_setr_epi32(s4, s4, s4, s4, s5, s5, s5, s5, s6, s6, s6, s6, s7, s7, s7, s7);

            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dot01, sc01));
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dot23, sc23));

            let b_off = half * 8;
            sum_minus += s0 * (q8b.bsums[b_off] as i32)
                + s1 * (q8b.bsums[b_off + 1] as i32)
                + s2 * (q8b.bsums[b_off + 2] as i32)
                + s3 * (q8b.bsums[b_off + 3] as i32)
                + s4 * (q8b.bsums[b_off + 4] as i32)
                + s5 * (q8b.bsums[b_off + 5] as i32)
                + s6 * (q8b.bsums[b_off + 6] as i32)
                + s7 * (q8b.bsums[b_off + 7] as i32);
        }

        let sum_q = hsum_epi32_512(acc) - 32 * sum_minus;
        sumf += (d_w * q8b.d) * (sum_q as f32);
    }
    sumf
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn dot_q4_k_q8_k_vnni(_row: &[u8], _q8: &[BlockQ8K]) -> f32 {
    0.0
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn dot_q6_k_q8_k_vnni(_row: &[u8], _q8: &[BlockQ8K]) -> f32 {
    0.0
}

// ============================================================================
// Portable Quantized Dot Kernels (Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, F32, F16, BF16)
// ============================================================================

#[inline(always)]
pub fn dot_q4_0(row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 32;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &row[b * 18..(b + 1) * 18];
        let d = read_f16_le(blk, 0);
        let qs = &blk[2..18];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0f32;
        for j in 0..16 {
            let v0 = ((qs[j] & 0x0F) as i32 - 8) as f32;
            let v1 = ((qs[j] >> 4) as i32 - 8) as f32;
            s += v0 * xb[j] + v1 * xb[j + 16];
        }
        sumf += d * s;
    }
    sumf
}

#[inline(always)]
pub fn dot_q5_0(row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 32;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &row[b * 22..(b + 1) * 22];
        let d = read_f16_le(blk, 0);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0f32;
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let v0 = (((qs[j] & 0x0F) as i32 | xh0) - 16) as f32;
            let v1 = (((qs[j] >> 4) as i32 | xh1) - 16) as f32;
            s += v0 * xb[j] + v1 * xb[j + 16];
        }
        sumf += d * s;
    }
    sumf
}

#[inline(always)]
pub fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 32;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &row[b * 34..(b + 1) * 34];
        let d = read_f16_le(blk, 0);
        let qs = &blk[2..34];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0f32;
        for j in 0..32 {
            s += ((qs[j] as i8) as f32) * xb[j];
        }
        sumf += d * s;
    }
    sumf
}

#[inline(always)]
pub fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &row[b * 144..(b + 1) * 144];
        let d = read_f16_le(blk, 0);
        let dmin = read_f16_le(blk, 2);
        let sc = &blk[4..16];
        let qs = &blk[16..144];
        let xb = &x[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, sc);
            let (sc2, m2) = get_scale_min_k4(is + 1, sc);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);

            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let xlo = &xb[chunk * 64..chunk * 64 + 32];
            let xhi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            let mut s_lo = 0.0f32;
            let mut sum_xlo = 0.0f32;
            let mut s_hi = 0.0f32;
            let mut sum_xhi = 0.0f32;
            for l in 0..32 {
                let qb = q[l];
                let xl = xlo[l];
                let xh = xhi[l];
                s_lo += ((qb & 0x0F) as f32) * xl;
                sum_xlo += xl;
                s_hi += ((qb >> 4) as f32) * xh;
                sum_xhi += xh;
            }
            sumf += d1 * s_lo - min1 * sum_xlo + d2 * s_hi - min2 * sum_xhi;
            is += 2;
        }
    }
    sumf
}

#[inline(always)]
pub fn dot_q5_k(row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &row[b * 176..(b + 1) * 176];
        let d = read_f16_le(blk, 0);
        let dmin = read_f16_le(blk, 2);
        let sc = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let xb = &x[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, sc);
            let (sc2, m2) = get_scale_min_k4(is + 1, sc);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let ql = &qs[chunk * 32..(chunk + 1) * 32];
            let xlo = &xb[chunk * 64..chunk * 64 + 32];
            let xhi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            let mut s_lo = 0.0f32;
            let mut sum_xlo = 0.0f32;
            let mut s_hi = 0.0f32;
            let mut sum_xhi = 0.0f32;
            for l in 0..32 {
                let q0 = ((ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 }) as f32;
                let q1 = ((ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 }) as f32;
                s_lo += q0 * xlo[l];
                sum_xlo += xlo[l];
                s_hi += q1 * xhi[l];
                sum_xhi += xhi[l];
            }
            sumf += d1 * s_lo - min1 * sum_xlo + d2 * s_hi - min2 * sum_xhi;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    sumf
}

#[inline(always)]
pub fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &row[b * 210..(b + 1) * 210];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = read_f16_le(blk, 208);
        let xb = &x[b * 256..(b + 1) * 256];

        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let xh = &xb[half * 128..(half + 1) * 128];

            for sub in 0..2 {
                let l0 = sub * 16;
                let s0 = (sc[sub] as i8) as f32;
                let s2 = (sc[sub + 2] as i8) as f32;
                let s4 = (sc[sub + 4] as i8) as f32;
                let s6 = (sc[sub + 6] as i8) as f32;
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for k in 0..16 {
                    let l = l0 + k;
                    let qh_b = qh[l];
                    let ql0 = ql[l];
                    let ql32 = ql[l + 32];
                    let q1 = (((ql0 & 0x0F) | (((qh_b >> 0) & 3) << 4)) as i32 - 32) as f32;
                    let q2 = (((ql32 & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32 - 32) as f32;
                    let q3 = (((ql0 >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32) as f32;
                    let q4 = (((ql32 >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32) as f32;
                    a0 += q1 * xh[l];
                    a1 += q2 * xh[l + 32];
                    a2 += q3 * xh[l + 64];
                    a3 += q4 * xh[l + 96];
                }
                sumf += d * (s0 * a0 + s2 * a1 + s4 * a2 + s6 * a3);
            }
        }
    }
    sumf
}

#[inline(always)]
pub fn dot_f32(row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let mut sum = 0.0f32;
    for i in 0..n {
        let o = i * 4;
        sum += f32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]) * x[i];
    }
    sum
}

#[inline(always)]
pub fn dot_f16(row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += read_f16_le(row, i * 2) * x[i];
    }
    sum
}

#[inline(always)]
pub fn dot_bf16(row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let mut sum = 0.0f32;
    for i in 0..n {
        let hi = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]) as u32;
        sum += f32::from_bits(hi << 16) * x[i];
    }
    sum
}

pub fn row_stride_bytes(cols: usize, ggml_type: u32) -> usize {
    match ggml_type {
        GGML_TYPE_F32 => cols * 4,
        GGML_TYPE_F16 | GGML_TYPE_BF16 => cols * 2,
        GGML_TYPE_Q4_0 => (cols / 32) * 18,
        GGML_TYPE_Q5_0 => (cols / 32) * 22,
        GGML_TYPE_Q8_0 => (cols / 32) * 34,
        GGML_TYPE_Q4_K => (cols / 256) * 144,
        GGML_TYPE_Q5_K => (cols / 256) * 176,
        GGML_TYPE_Q6_K => (cols / 256) * 210,
        _ => panic!("Unsupported ggml_type {} in matvec", ggml_type),
    }
}

#[inline(always)]
pub fn dot_row(row: &[u8], x: &[f32], ggml_type: u32) -> f32 {
    match ggml_type {
        GGML_TYPE_Q4_K => dot_q4_k(row, x),
        GGML_TYPE_Q5_K => dot_q5_k(row, x),
        GGML_TYPE_Q6_K => dot_q6_k(row, x),
        GGML_TYPE_Q4_0 => dot_q4_0(row, x),
        GGML_TYPE_Q5_0 => dot_q5_0(row, x),
        GGML_TYPE_Q8_0 => dot_q8_0(row, x),
        GGML_TYPE_F32 => dot_f32(row, x),
        GGML_TYPE_F16 => dot_f16(row, x),
        GGML_TYPE_BF16 => dot_bf16(row, x),
        _ => panic!("Unsupported ggml_type {}", ggml_type),
    }
}

pub fn dequant_row(row: &[u8], ggml_type: u32, out: &mut [f32]) {
    let cols = out.len();
    match ggml_type {
        GGML_TYPE_F32 => {
            for i in 0..cols {
                let o = i * 4;
                out[i] = f32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
            }
        }
        GGML_TYPE_F16 => {
            for i in 0..cols {
                out[i] = read_f16_le(row, i * 2);
            }
        }
        GGML_TYPE_BF16 => {
            for i in 0..cols {
                let hi = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]) as u32;
                out[i] = f32::from_bits(hi << 16);
            }
        }
        GGML_TYPE_Q4_0 => {
            let nb = cols / 32;
            for b in 0..nb {
                let blk = &row[b * 18..(b + 1) * 18];
                let d = read_f16_le(blk, 0);
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[b * 32 + j] = d * ((qs[j] & 0x0F) as i32 - 8) as f32;
                    out[b * 32 + j + 16] = d * ((qs[j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        GGML_TYPE_Q5_0 => {
            let nb = cols / 32;
            for b in 0..nb {
                let blk = &row[b * 22..(b + 1) * 22];
                let d = read_f16_le(blk, 0);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    out[b * 32 + j] = d * (((qs[j] & 0x0F) as i32 | xh0) - 16) as f32;
                    out[b * 32 + j + 16] = d * (((qs[j] >> 4) as i32 | xh1) - 16) as f32;
                }
            }
        }
        GGML_TYPE_Q8_0 => {
            let nb = cols / 32;
            for b in 0..nb {
                let blk = &row[b * 34..(b + 1) * 34];
                let d = read_f16_le(blk, 0);
                let qs = &blk[2..34];
                for j in 0..32 {
                    out[b * 32 + j] = d * ((qs[j] as i8) as f32);
                }
            }
        }
        GGML_TYPE_Q4_K => {
            let nb = cols / 256;
            for b in 0..nb {
                let blk = &row[b * 144..(b + 1) * 144];
                let d = read_f16_le(blk, 0);
                let dmin = read_f16_le(blk, 2);
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let yb = &mut out[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, sc);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    for l in 0..32 {
                        yb[chunk * 64 + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                        yb[chunk * 64 + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                    is += 2;
                }
            }
        }
        GGML_TYPE_Q5_K => {
            let nb = cols / 256;
            for b in 0..nb {
                let blk = &row[b * 176..(b + 1) * 176];
                let d = read_f16_le(blk, 0);
                let dmin = read_f16_le(blk, 2);
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let yb = &mut out[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, sc);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let ql = &qs[chunk * 32..(chunk + 1) * 32];
                    for l in 0..32 {
                        let q0 = ((ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 }) as f32;
                        let q1 = ((ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 }) as f32;
                        yb[chunk * 64 + l] = d1 * q0 - min1;
                        yb[chunk * 64 + 32 + l] = d2 * q1 - min2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GGML_TYPE_Q6_K => {
            let nb = cols / 256;
            for b in 0..nb {
                let blk = &row[b * 210..(b + 1) * 210];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = read_f16_le(blk, 208);
                let yb = &mut out[b * 256..(b + 1) * 256];
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let yh = &mut yb[half * 128..(half + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let qh_b = qh[l];
                        let q1 = (((ql[l] & 0x0F) | (((qh_b >> 0) & 3) << 4)) as i32 - 32) as f32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32 - 32) as f32;
                        let q3 = (((ql[l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32) as f32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32) as f32;
                        yh[l] = d * ((sc[is] as i8) as f32) * q1;
                        yh[l + 32] = d * ((sc[is + 2] as i8) as f32) * q2;
                        yh[l + 64] = d * ((sc[is + 4] as i8) as f32) * q3;
                        yh[l + 96] = d * ((sc[is + 6] as i8) as f32) * q4;
                    }
                }
            }
        }
        _ => panic!("Unsupported dequant_row type {}", ggml_type),
    }
}

// ============================================================================
// High-Throughput Parallel MatVec / BatchMatVec / TEAL Sparse
// ============================================================================

pub fn matvec(w: &[u8], rows: usize, cols: usize, ggml_type: u32, x: &[f32], y: &mut [f32], threads: usize) {
    let stride = row_stride_bytes(cols, ggml_type);
    let y_ptr = y.as_mut_ptr() as usize;

    if has_avx512_vnni() && (ggml_type == GGML_TYPE_Q4_K || ggml_type == GGML_TYPE_Q6_K) {
        let q8 = quantize_row_q8_k(x);
        if ggml_type == GGML_TYPE_Q4_K {
            parallel_for_rows(rows, threads, |r0, r1| unsafe {
                let dst = y_ptr as *mut f32;
                for r in r0..r1 {
                    *dst.add(r) = dot_q4_k_q8_k_vnni(&w[r * stride..(r + 1) * stride], &q8);
                }
            });
        } else {
            parallel_for_rows(rows, threads, |r0, r1| unsafe {
                let dst = y_ptr as *mut f32;
                for r in r0..r1 {
                    *dst.add(r) = dot_q6_k_q8_k_vnni(&w[r * stride..(r + 1) * stride], &q8);
                }
            });
        }
        return;
    }

    parallel_for_rows(rows, threads, |r0, r1| unsafe {
        let dst = y_ptr as *mut f32;
        for r in r0..r1 {
            *dst.add(r) = dot_row(&w[r * stride..(r + 1) * stride], x, ggml_type);
        }
    });
}

pub fn matvec_batch(
    w: &[u8],
    rows: usize,
    cols: usize,
    ggml_type: u32,
    xs: &[&[f32]],
    ys: &mut [Vec<f32>],
    threads: usize,
) {
    let bsz = xs.len();
    if bsz == 0 {
        return;
    }
    if bsz == 1 {
        matvec(w, rows, cols, ggml_type, xs[0], &mut ys[0], threads);
        return;
    }
    let stride = row_stride_bytes(cols, ggml_type);
    let y_ptrs: Vec<usize> = ys.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();

    if has_avx512_vnni() && (ggml_type == GGML_TYPE_Q4_K || ggml_type == GGML_TYPE_Q6_K) {
        let q8s: Vec<Vec<BlockQ8K>> = xs.iter().map(|x| quantize_row_q8_k(x)).collect();
        if ggml_type == GGML_TYPE_Q4_K {
            parallel_for_rows(rows, threads, |r0, r1| unsafe {
                for r in r0..r1 {
                    let row = &w[r * stride..(r + 1) * stride];
                    for b in 0..bsz {
                        *(y_ptrs[b] as *mut f32).add(r) = dot_q4_k_q8_k_vnni(row, &q8s[b]);
                    }
                }
            });
        } else {
            parallel_for_rows(rows, threads, |r0, r1| unsafe {
                for r in r0..r1 {
                    let row = &w[r * stride..(r + 1) * stride];
                    for b in 0..bsz {
                        *(y_ptrs[b] as *mut f32).add(r) = dot_q6_k_q8_k_vnni(row, &q8s[b]);
                    }
                }
            });
        }
        return;
    }

    parallel_for_rows(rows, threads, |r0, r1| unsafe {
        for r in r0..r1 {
            let row = &w[r * stride..(r + 1) * stride];
            for b in 0..bsz {
                *(y_ptrs[b] as *mut f32).add(r) = dot_row(row, xs[b], ggml_type);
            }
        }
    });
}

pub fn matvec_active_rows(
    w: &[u8],
    rows: usize,
    cols: usize,
    ggml_type: u32,
    x: &[f32],
    active_rows: &[bool],
    y: &mut [f32],
    threads: usize,
) {
    let stride = row_stride_bytes(cols, ggml_type);
    let y_ptr = y.as_mut_ptr() as usize;

    if has_avx512_vnni() && (ggml_type == GGML_TYPE_Q4_K || ggml_type == GGML_TYPE_Q6_K) {
        let q8 = quantize_row_q8_k(x);
        if ggml_type == GGML_TYPE_Q4_K {
            parallel_for_rows(rows, threads, |r0, r1| unsafe {
                let dst = y_ptr as *mut f32;
                for r in r0..r1 {
                    *dst.add(r) = if active_rows[r] {
                        dot_q4_k_q8_k_vnni(&w[r * stride..(r + 1) * stride], &q8)
                    } else {
                        0.0
                    };
                }
            });
        } else {
            parallel_for_rows(rows, threads, |r0, r1| unsafe {
                let dst = y_ptr as *mut f32;
                for r in r0..r1 {
                    *dst.add(r) = if active_rows[r] {
                        dot_q6_k_q8_k_vnni(&w[r * stride..(r + 1) * stride], &q8)
                    } else {
                        0.0
                    };
                }
            });
        }
        return;
    }

    parallel_for_rows(rows, threads, |r0, r1| unsafe {
        let dst = y_ptr as *mut f32;
        for r in r0..r1 {
            *dst.add(r) = if active_rows[r] {
                dot_row(&w[r * stride..(r + 1) * stride], x, ggml_type)
            } else {
                0.0
            };
        }
    });
}

pub fn matvec_sparse_inputs(
    w: &[u8],
    rows: usize,
    cols: usize,
    ggml_type: u32,
    x: &[f32],
    threads: usize,
    y: &mut [f32],
) {
    matvec(w, rows, cols, ggml_type, x, y, threads);
}

// ============================================================================
// Norms, RoPE, Activations, Multi-Quant Self-Test
// ============================================================================

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for i in 0..n {
        ss += x[i] * x[i];
    }
    let inv = 1.0f32 / ((ss / (n as f32)) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0f32 / ((ss / (n as f32)) + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * w[i];
    }
}

pub fn rope_neox_inplace(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / freq_base.powf((2 * i) as f32 / (head_dim as f32));
            let theta = p * freq;
            let (s, c) = theta.sin_cos();
            let v0 = vec[base + i];
            let v1 = vec[base + i + half];
            vec[base + i] = v0 * c - v1 * s;
            vec[base + i + half] = v0 * s + v1 * c;
        }
    }
}

pub fn rope_norm_inplace(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / freq_base.powf((2 * i) as f32 / (head_dim as f32));
            let theta = p * freq;
            let (s, c) = theta.sin_cos();
            let v0 = vec[base + 2 * i];
            let v1 = vec[base + 2 * i + 1];
            vec[base + 2 * i] = v0 * c - v1 * s;
            vec[base + 2 * i + 1] = v0 * s + v1 * c;
        }
    }
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

pub fn softmax_inplace(x: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 4;
        out.push(f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]));
    }
    out
}

pub fn run_vnni_self_test() -> Result<(f32, f32, bool), String> {
    let vnni = has_avx512_vnni();
    let cols = 2048usize;
    let nb = cols / 256;
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u8 = || -> u8 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed & 0xFF) as u8
    };

    let mut x = vec![0.0f32; cols];
    for v in &mut x {
        *v = ((next_u8() as f32 / 127.5) - 1.0) * 1.3;
    }
    let q8 = quantize_row_q8_k(&x);

    let mut row_q4 = vec![0u8; nb * 144];
    for b in 0..nb {
        let blk = &mut row_q4[b * 144..(b + 1) * 144];
        blk[0] = 0x00; blk[1] = 0x2C; blk[2] = 0x00; blk[3] = 0x28;
        for i in 4..144 { blk[i] = next_u8(); }
    }
    let mut row_q6 = vec![0u8; nb * 210];
    for b in 0..nb {
        let blk = &mut row_q6[b * 210..(b + 1) * 210];
        for i in 0..208 { blk[i] = next_u8(); }
        blk[208] = 0x00; blk[209] = 0x2C;
    }
    let mut row_q5k = vec![0u8; nb * 176];
    for b in 0..nb {
        let blk = &mut row_q5k[b * 176..(b + 1) * 176];
        blk[0] = 0x00; blk[1] = 0x2C; blk[2] = 0x00; blk[3] = 0x28;
        for i in 4..176 { blk[i] = next_u8(); }
    }

    // Verify Q5_K dot vs dequant_row dot exactness
    let mut deq5 = vec![0.0f32; cols];
    dequant_row(&row_q5k, GGML_TYPE_Q5_K, &mut deq5);
    let dot5_ref: f32 = deq5.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let dot5_got = dot_q5_k(&row_q5k, &x);
    if (dot5_got - dot5_ref).abs() > 1e-2 {
        return Err(format!("Q5_K dot mismatch ref={} got={}", dot5_ref, dot5_got));
    }

    let ref_q4 = dot_q4_k(&row_q4, &x);
    let ref_q6 = dot_q6_k(&row_q6, &x);
    let (got_q4, got_q6) = if vnni {
        unsafe { (dot_q4_k_q8_k_vnni(&row_q4, &q8), dot_q6_k_q8_k_vnni(&row_q6, &q8)) }
    } else {
        (ref_q4, ref_q6)
    };

    let rel_q4 = (got_q4 - ref_q4).abs() / ref_q4.abs().max(1e-3);
    let rel_q6 = (got_q6 - ref_q6).abs() / ref_q6.abs().max(1e-3);
    if rel_q4 > 0.03 || rel_q6 > 0.03 {
        return Err(format!("VNNI mismatch Q4_K rel={} Q6_K rel={}", rel_q4, rel_q6));
    }
    Ok((rel_q4, rel_q6, vnni))
}
