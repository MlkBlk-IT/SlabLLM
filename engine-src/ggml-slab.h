#pragma once

// SlabLLM Engine v2.0 — Native NVMe Direct-I/O & Bounded-RAM MoE Expert Slab Cache for ggml
// Original architecture by Malik Belkacemi (MlkBlk-IT), integrated directly into ggml/llama.cpp (MIT License).

#include "ggml.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_slab_stats {
    bool     enabled;
    int32_t  ram_budget_mb;
    double   ram_used_mb;
    int32_t  total_slots;
    int32_t  used_slots;
    int32_t  registered_tensors;
    double   total_virtual_mb;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t prefetch_hits;
    uint64_t nvme_read_bytes;
    double   nvme_read_ms;
} ggml_slab_stats;

// Configure SlabLLM NVMe MoE cache before model load:
//   ram_budget_mb == 0  -> disabled (100% standard llama.cpp behavior)
//   ram_budget_mb == -1 -> auto-compute safe budget from live OS RAM and max_sys_ram_pct (default 70%)
//   ram_budget_mb > 0   -> explicit hard RAM cap in MiB for cached MoE expert slabs
GGML_API void   ggml_slab_configure(int32_t ram_budget_mb, int32_t max_sys_ram_pct);
GGML_API bool   ggml_slab_is_enabled(void);
GGML_API void   ggml_slab_reset(void);

// Sentinel pointer assigned to virtualized MoE tensors (0 bytes of RAM allocated upfront)
GGML_API void * ggml_slab_sentinel_ptr(void);
GGML_API bool   ggml_slab_is_sentinel(const void * ptr);
GGML_API bool   ggml_slab_is_tensor(const struct ggml_tensor * tensor);

// Register a 3D MoE expert tensor backed by NVMe Direct-I/O
GGML_API bool   ggml_slab_register_tensor(
        const struct ggml_tensor * tensor,
        const char * file_path,
        uint64_t file_offset,
        size_t expert_stride_bytes,
        int32_t n_experts);

// Submit async OVERLAPPED Direct-I/O prefetch reads for active cache-missed experts in a layer
GGML_API void   ggml_slab_prefetch_active(
        const struct ggml_tensor * tensor,
        const int64_t * matrix_row_counts,
        int32_t n_experts);

// Acquire expert pointer (called by thread ith==0; returns cached RAM pointer or completes async NVMe read)
GGML_API const void * ggml_slab_acquire_expert(
        const struct ggml_tensor * tensor,
        int32_t expert_idx);

// Retrieve active expert pointer published by ith==0 for all worker threads after ggml_barrier
GGML_API const void * ggml_slab_get_active_ptr(const struct ggml_tensor * tensor);

// Live engine telemetry
GGML_API ggml_slab_stats ggml_slab_get_stats(void);

#ifdef __cplusplus
}
#endif
