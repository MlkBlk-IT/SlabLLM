#pragma once

// SlabLLM v3.9: compute raw GGUF experts with the exact float order of the repacked 8x8 GEMV kernels.
// Only valid where stock would use those kernels (ggml_repack_slab_can_compute).

#include "ggml.h"
#include "ggml-cpu-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_slab_raw_type_supported(enum ggml_type type, int64_t n, int64_t nrows);

// rows [r0, r1) of one weight matrix times ny quantized activation rows; r0 and r1 are multiples of 8
void ggml_slab_raw_gemv(enum ggml_type type, int64_t n, const void * w, size_t stride, int64_t r0, int64_t r1,
                        const void * const * ys, float * const * ss, int ny);

void ggml_slab_raw_compute_expert(const struct ggml_compute_params * params, struct ggml_tensor * dst,
                                  const void * src0_cur, int64_t nr1, const void * wdata,
                                  size_t nbw1, size_t nbw2, const void * mmid_rows);

#ifdef __cplusplus
}
#endif
