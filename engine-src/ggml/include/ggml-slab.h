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
    char     detected_arch[64];
    int32_t  ram_cap_pct, io_handles, ioring_depth;
    bool     auto_mode, xpf_enabled, lookahead_enabled, lazy_ple_enabled, mtp_detected, mtp_enabled;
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
    uint64_t total_evictions;
    int32_t  total_experts;
    size_t   slot_bytes_aligned;
    // Cumulative profiling counters; subtract snapshots for request deltas.
    double   victim_ms;
    double   repack_ms;
    double   io_wait_ms;
    uint64_t xpf_submitted;
    uint64_t lookahead_submitted;
    uint64_t lookahead_hits;
    double   prepare_ms;  // time spent inside prepare_layer, workers are idle meanwhile
    double   moe_op_ms;   // wall time of every MUL_MAT_ID op, counted with the slab on or off
    uint64_t raw_deferred;        // raw residents sent back to the repack pass
    uint64_t raw_computes;        // experts computed raw in a float order that is not stock's: must stay 0
    uint64_t raw_kernel_computes; // experts computed raw by a kernel that reproduces stock's float order
    uint64_t fused_pairs;         // up/gate pairs that shared one quantized input and one routing
    uint64_t ram_trims;           // slots given back to the OS to respect the RAM cap
    int32_t  parked_slots;        // slots currently out of service for that reason
    uint64_t prefill_bypasses;    // prefill inserts kept out of the decode hot set
    uint64_t classlru_protections;// current-layer experts skipped by ClassLRU eviction
    uint64_t gate_mass_evictions;
    uint64_t late_layer_protections;
    uint64_t wave_prefill_dedups;
    double   pages_output_s;
} ggml_slab_stats;

typedef struct ggml_slab_layer_stats {
    uint32_t tensor_id;
    int32_t  n_experts;
    int32_t  resident_slots;
    size_t   expert_stride_bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t prefetch_hits;
    uint64_t evictions;
    uint64_t bytes_read;
    double   io_wait_ms;
} ggml_slab_layer_stats;

// Configure SlabLLM NVMe MoE cache before model load:
//   ram_budget_mb == 0  -> disabled (100% standard llama.cpp behavior)
//   ram_budget_mb == -1 -> auto-compute safe budget from live OS RAM and max_sys_ram_pct (default 70%)
//   ram_budget_mb > 0   -> explicit hard RAM cap in MiB for cached MoE expert slabs
GGML_API void   ggml_slab_configure(int32_t ram_budget_mb, int32_t max_sys_ram_pct);
GGML_API void   ggml_slab_set_warm_profile(const char * path); // NULL/empty = auto next to the first GGUF
GGML_API void   ggml_slab_set_evict_mode(const char * mode);   // "classlru" (default) or "lru"
GGML_API void   ggml_slab_flush_telemetry(void);               // emit [SLAB_V50] after >=1 NVMe read
GGML_API bool   ggml_slab_idle_release(void);                  // drop expert arena, keep tensors/HTTP
GGML_API bool   ggml_slab_idle_wake(void);                     // realloc arena after idle-sleep
GGML_API void   ggml_slab_save_warm_profile(void);
GGML_API void   ggml_slab_load_warm_profile(void);
GGML_API void   ggml_slab_set_auto_info(const char * arch, bool auto_mode, bool lazy_ple, bool mtp_detected, bool mtp_enabled);
// Add 512 MiB to the auto budget reserve when a large non-expert tensor remains mmap-backed.
GGML_API void   ggml_slab_set_large_mmap_tensor(bool present);
GGML_API bool   ggml_slab_is_enabled(void);
GGML_API void   ggml_slab_reset(void);
GGML_API void   ggml_slab_set_no_repack(bool no_repack);
GGML_API bool   ggml_slab_no_repack(void);
// Call after the model is loaded: false when the RAM cap does not leave room for the smallest working arena
GGML_API bool   ggml_slab_preflight(void);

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

// SlabLLM v3.4: acquire expert pointer and report whether slot data is already repacked
GGML_API const void * ggml_slab_acquire_expert_ex(
        const struct ggml_tensor * tensor,
        int32_t expert_idx,
        bool * out_is_repacked);

// SlabLLM v3.4: callback-based repack-at-admission (keeps ggml-slab.cpp 100% ISA-agnostic across all ggml-cpu-*.dll)
typedef int (*ggml_slab_repack_cb)(
        const struct ggml_tensor * tensor,
        const void * raw_src,
        void * dst_repacked,
        size_t nbytes);

GGML_API bool ggml_slab_repack_active_slot(
        const struct ggml_tensor * tensor,
        int32_t expert_idx,
        ggml_slab_repack_cb cb);

// SlabLLM v3.3: single-lock batched layer prep — fills out_hit_ptrs[e] for all resident ready hits,
// submits async NVMe reads (QD=K) for all misses, returns number of misses pending.
GGML_API int32_t ggml_slab_prepare_layer(
        const struct ggml_tensor * tensor,
        const int64_t * matrix_row_counts,
        int32_t n_experts,
        const void ** out_hit_ptrs);

GGML_API void ggml_slab_release_layer_hits(void);
// v3.9: called before each miss, pins the experts of the tensor that are still to be computed
GGML_API void ggml_slab_begin_misses(const struct ggml_tensor * tensor, const int32_t * pending, int32_t n_pending, int32_t n_experts);
GGML_API void ggml_slab_refill_layer(const struct ggml_tensor * tensor, int32_t current,
        const int32_t * pending, int32_t n_pending, int32_t n_experts, bool prefill);

GGML_API int32_t ggml_slab_prepare_layer_v38(const struct ggml_tensor * tensor,
        const int64_t * counts, int32_t n, const void ** ptrs, uint8_t * repacked, bool is_prefill);

// v3.9: want_repacked = stock computes this tensor repacked, so a raw resident expert is not a usable hit
GGML_API int32_t ggml_slab_prepare_layer_v39(const struct ggml_tensor * tensor,
        const int64_t * counts, int32_t n, const void ** ptrs, uint8_t * repacked, bool is_prefill, bool want_repacked);
GGML_API void ggml_slab_note_raw_compute(bool exact);
GGML_API void ggml_slab_note_fused_pair(void);

// SlabLLM v3.4: single-lock batched layer prep with per-hit repack status
GGML_API int32_t ggml_slab_prepare_layer_v34(
        const struct ggml_tensor * tensor,
        const int64_t * matrix_row_counts,
        int32_t n_experts,
        const void ** out_hit_ptrs,
        uint8_t * out_hit_repacked);

// SlabLLM v2.1: true if expert is resident in RAM cache and NOT currently inflight (for hits-first scheduling)
GGML_API bool   ggml_slab_is_cached_ready(
        const struct ggml_tensor * tensor,
        int32_t expert_idx);

// Retrieve active expert pointer published by ith==0 for all worker threads after ggml_barrier
GGML_API const void * ggml_slab_get_active_ptr(const struct ggml_tensor * tensor);

// Live engine telemetry
GGML_API ggml_slab_stats ggml_slab_get_stats(void);
GGML_API int32_t ggml_slab_get_layer_stats(ggml_slab_layer_stats * out, int32_t max_layers);

GGML_API bool ggml_slab_repack_rotate_enabled(void);
GGML_API void * ggml_slab_repack_begin(const struct ggml_tensor * tensor, int32_t expert);
GGML_API const void * ggml_slab_repack_finish(const struct ggml_tensor * tensor, int32_t expert, bool success);
GGML_API void ggml_slab_require_raw(const struct ggml_tensor * tensor);

GGML_API bool ggml_slab_repack_rotate_enabled(void);
GGML_API void * ggml_slab_repack_begin(const struct ggml_tensor * tensor, int32_t expert);
GGML_API const void * ggml_slab_repack_finish(const struct ggml_tensor * tensor, int32_t expert, bool success);
GGML_API void ggml_slab_require_raw(const struct ggml_tensor * tensor);

// SlabLLM v3.5-step2: parallel repack-at-admission helpers
GGML_API bool ggml_slab_repack_rotate_enabled(void);
GGML_API void * ggml_slab_repack_begin(const struct ggml_tensor * tensor, int32_t expert);
GGML_API const void * ggml_slab_repack_finish(const struct ggml_tensor * tensor, int32_t expert, bool success);
GGML_API void ggml_slab_require_raw(const struct ggml_tensor * tensor);
GGML_API void * ggml_slab_get_repack_scratch(size_t * out_bytes);
GGML_API void   ggml_slab_mark_slot_repacked(const struct ggml_tensor * tensor, int32_t expert_idx);
GGML_API void   ggml_slab_add_prof_repack_ms(double ms);
GGML_API void   ggml_slab_add_moe_op_us(int64_t us);

// SlabLLM v3.5-step3b: NVMe completion-order scheduling — block until the first of expert_ids[] completes
// (or is already cached-ready / completed-overlapped). Returns index i (0..n_experts-1) or 0 as fallback.
GGML_API int ggml_slab_wait_any_expert(const struct ggml_tensor * tensor, const int * expert_ids, int n_experts);

#ifdef __cplusplus
}
#endif
