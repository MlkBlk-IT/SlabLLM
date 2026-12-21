// SlabLLM Engine v2.0 — Native NVMe Direct-I/O & Bounded-RAM MoE Expert Slab Cache for ggml
// Ported from Malik Belkacemi's SlabLLM (slab-core async_io.rs + nvme_cache.rs) into ggml-base (MIT License).

#include "ggml-slab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#endif

namespace {

constexpr size_t SLAB_ALIGN = 4096;
constexpr int    SLAB_MAX_INFLIGHT = 8;

static uint8_t g_slab_sentinel_byte = 0x5B;

static size_t align_down(size_t v, size_t a) { return v & ~(a - 1); }
static size_t align_up(size_t v, size_t a)   { return (v + a - 1) & ~(a - 1); }

static bool query_os_ram_mb(double & total_mb, double & avail_mb) {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    total_mb = (double)ms.ullTotalPhys / (1024.0 * 1024.0);
    avail_mb = (double)ms.ullAvailPhys / (1024.0 * 1024.0);
    return total_mb > 0.0;
#elif defined(__APPLE__)
    uint64_t tot = 0;
    size_t sz = sizeof(tot);
    if (sysctlbyname("hw.memsize", &tot, &sz, nullptr, 0) != 0) return false;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) != KERN_SUCCESS) return false;
    vm_size_t ps = 4096;
    host_page_size(mach_host_self(), &ps);
    total_mb = (double)tot / (1024.0 * 1024.0);
    avail_mb = (double)((uint64_t)(vm.free_count + vm.inactive_count) * ps) / (1024.0 * 1024.0);
    return total_mb > 0.0;
#else
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) return false;
    uint64_t tot_kb = 0, avail_kb = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemTotal:", 9) == 0) std::sscanf(line + 9, "%llu", (unsigned long long *)&tot_kb);
        else if (std::strncmp(line, "MemAvailable:", 13) == 0) std::sscanf(line + 13, "%llu", (unsigned long long *)&avail_kb);
    }
    std::fclose(f);
    total_mb = (double)tot_kb / 1024.0;
    avail_mb = (double)avail_kb / 1024.0;
    return total_mb > 0.0;
#endif
}

struct DirectFile {
    std::string path;
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    bool open_direct(const std::string & p) {
        path = p;
#if defined(_WIN32)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
        std::wstring wp(wlen > 0 ? wlen : 1, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, wp.data(), wlen);
        handle = CreateFileW(
            wp.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        return handle != INVALID_HANDLE_VALUE;
#elif defined(__APPLE__)
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd >= 0) {
            fcntl(fd, F_NOCACHE, 1);
        }
        return fd >= 0;
#else
        fd = ::open(p.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) fd = ::open(p.c_str(), O_RDONLY);
        return fd >= 0;
#endif
    }

    ~DirectFile() {
#if defined(_WIN32)
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
    }
};

struct SlabTensorDesc {
    uint32_t tensor_id = 0;
    std::shared_ptr<DirectFile> file;
    uint64_t file_offset = 0;
    size_t   expert_stride = 0;
    int32_t  n_experts = 0;
    const void * active_ptr = nullptr;
};

struct ExpertKey {
    uint32_t tensor_id;
    int32_t  expert_idx;
    bool operator==(const ExpertKey & o) const {
        return tensor_id == o.tensor_id && expert_idx == o.expert_idx;
    }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey & k) const noexcept {
        return (static_cast<size_t>(k.tensor_id) << 20) ^ static_cast<size_t>(k.expert_idx);
    }
};

struct CacheSlot {
    bool      occupied = false;
    ExpertKey key{0, -1};
    uint8_t * base_aligned = nullptr; // 4KB-aligned buffer inside arena
    size_t    data_pad = 0;           // offset inside base_aligned where expert bytes begin
    uint64_t  last_tick = 0;
    uint32_t  freq = 0;
};

struct PrefetchSlot {
    bool      active = false;
    ExpertKey key{0, -1};
    int32_t   cache_slot = -1;
    uint64_t  req_bytes = 0;
    std::chrono::steady_clock::time_point t_start;
#if defined(_WIN32)
    OVERLAPPED ov{};
    HANDLE     evt = nullptr;
#endif
};

struct SlabEngineState {
    std::mutex mtx;
    bool    enabled = false;
    int32_t configured_budget_mb = 0;
    int32_t max_sys_ram_pct = 70;
    int32_t effective_budget_mb = 0;

    std::unordered_map<std::string, std::shared_ptr<DirectFile>> open_files;
    std::unordered_map<const struct ggml_tensor *, std::unique_ptr<SlabTensorDesc>> tensors;
    uint32_t next_tensor_id = 1;
    uint64_t total_virtual_bytes = 0;

    // Fixed-size aligned slab arena (allocated lazily on first acquire once max expert size is known)
    uint8_t * arena = nullptr;
    size_t    arena_bytes = 0;
    size_t    slot_bytes_aligned = 0;
    std::vector<CacheSlot> slots;
    std::unordered_map<ExpertKey, int32_t, ExpertKeyHash> key_to_slot;
    uint64_t tick = 0;

    // Async OVERLAPPED prefetch slots (up to SLAB_MAX_INFLIGHT)
    PrefetchSlot inflight[SLAB_MAX_INFLIGHT];

    // Telemetry
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t prefetch_hits = 0;
    uint64_t nvme_read_bytes = 0;
    double   nvme_read_ms = 0.0;

    void free_arena() {
        drain_all_inflight();
#if defined(_WIN32)
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (inflight[i].evt) {
                CloseHandle(inflight[i].evt);
                inflight[i].evt = nullptr;
            }
        }
        if (arena) {
            VirtualFree(arena, 0, MEM_RELEASE);
            arena = nullptr;
        }
#else
        if (arena) {
            std::free(arena);
            arena = nullptr;
        }
#endif
        arena_bytes = 0;
        slot_bytes_aligned = 0;
        slots.clear();
        key_to_slot.clear();
    }

    void reset() {
        free_arena();
        tensors.clear();
        open_files.clear();
        next_tensor_id = 1;
        total_virtual_bytes = 0;
        tick = 0;
        cache_hits = 0;
        cache_misses = 0;
        prefetch_hits = 0;
        nvme_read_bytes = 0;
        nvme_read_ms = 0.0;
    }

    void ensure_arena_for_stride(size_t max_expert_stride) {
        // Each slot needs aligned(expert_stride + 2 * SLAB_ALIGN) so any 4KB-aligned disk read fits cleanly
        const size_t needed_slot = align_up(max_expert_stride + 2 * SLAB_ALIGN, SLAB_ALIGN);
        if (arena && needed_slot <= slot_bytes_aligned) {
            return;
        }
        free_arena();

        // Compute effective budget in MiB
        int32_t budget_mb = configured_budget_mb;
        if (budget_mb < 0) {
            double tot_mb = 0.0, avail_mb = 0.0;
            if (query_os_ram_mb(tot_mb, avail_mb)) {
                double used_mb = std::max(0.0, tot_mb - avail_mb);
                double cap_mb  = tot_mb * (std::clamp(max_sys_ram_pct, 40, 90) / 100.0);
                // Keep 1536 MiB extra safety headroom for KV cache + compute scratch
                double headroom = std::max(512.0, cap_mb - used_mb - 1536.0);
                budget_mb = (int32_t)std::min(headroom, tot_mb * 0.45);
            } else {
                budget_mb = 4096;
            }
        }
        if (budget_mb < 256) budget_mb = 256;
        effective_budget_mb = budget_mb;

        size_t target_bytes = (size_t)budget_mb * 1024ULL * 1024ULL;
        size_t n_slots = std::max<size_t>(16, target_bytes / needed_slot);
        // Never allocate more RAM than total virtual expert bytes + 16 slots
        if (total_virtual_bytes > 0) {
            size_t max_useful = (total_virtual_bytes / std::max<size_t>(1, max_expert_stride)) + 16;
            n_slots = std::min(n_slots, std::max<size_t>(16, max_useful));
        }

        slot_bytes_aligned = needed_slot;
        arena_bytes = n_slots * slot_bytes_aligned;

#if defined(_WIN32)
        arena = (uint8_t *)VirtualAlloc(nullptr, arena_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            inflight[i].evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        }
#else
        if (posix_memalign((void **)&arena, SLAB_ALIGN, arena_bytes) != 0) {
            arena = nullptr;
        }
#endif
        if (!arena) {
            // Fallback to minimal 32-slot arena if huge allocation failed
            n_slots = 32;
            arena_bytes = n_slots * slot_bytes_aligned;
#if defined(_WIN32)
            arena = (uint8_t *)VirtualAlloc(nullptr, arena_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
            posix_memalign((void **)&arena, SLAB_ALIGN, arena_bytes);
#endif
        }

        slots.resize(n_slots);
        for (size_t i = 0; i < n_slots; ++i) {
            slots[i].occupied = false;
            slots[i].base_aligned = arena + i * slot_bytes_aligned;
            slots[i].data_pad = 0;
            slots[i].last_tick = 0;
            slots[i].freq = 0;
        }

        std::fprintf(stderr,
            "slabllm-engine: initialized NVMe Direct-I/O MoE Slab Arena: %.1f MiB (%zu slots x %.1f KiB) for %.1f MiB virtual MoE experts (cap=%d%% PC RAM)\n",
            arena_bytes / (1024.0 * 1024.0), n_slots, slot_bytes_aligned / 1024.0,
            total_virtual_bytes / (1024.0 * 1024.0), max_sys_ram_pct);
    }

    bool is_slot_inflight(int32_t sidx) const {
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (inflight[i].active && inflight[i].cache_slot == sidx) return true;
        }
        return false;
    }

    int32_t find_inflight_by_key(const ExpertKey & k) const {
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (inflight[i].active && inflight[i].key == k) return i;
        }
        return -1;
    }

    void complete_inflight(int idx) {
        auto & pf = inflight[idx];
        if (!pf.active) return;
#if defined(_WIN32)
        DWORD transferred = 0;
        if (pf.evt) {
            WaitForSingleObject(pf.evt, 30000);
        }
        // Find file handle via key? Not needed if we just WaitForSingleObject on OVERLAPPED event!
        (void)transferred;
#endif
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf.t_start).count();
        nvme_read_bytes += pf.req_bytes;
        nvme_read_ms += ms;
        pf.active = false;
    }

    void drain_all_inflight() {
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (inflight[i].active) complete_inflight(i);
        }
    }

    int32_t pick_victim_slot() {
        // First look for any empty slot
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!slots[i].occupied && !is_slot_inflight((int32_t)i)) {
                return (int32_t)i;
            }
        }
        // Periodic LFU decay every 8192 accesses
        if ((tick & 8191ULL) == 0) {
            for (auto & s : slots) {
                s.freq >>= 1;
            }
        }
        // Evict lowest score (LFU-Decay + LRU recency) among non-inflight slots
        int32_t best_idx = -1;
        uint64_t best_score = UINT64_MAX;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (is_slot_inflight((int32_t)i)) continue;
            // Combine frequency and recency: cold experts (freq <= 1) evicted first by oldest tick
            uint64_t age = tick - slots[i].last_tick;
            uint64_t score = ((uint64_t)slots[i].freq << 24) - std::min<uint64_t>(age, (1ULL << 23));
            if (best_idx < 0 || score < best_score) {
                best_score = score;
                best_idx = (int32_t)i;
            }
        }
        if (best_idx < 0) {
            drain_all_inflight();
            best_idx = 0;
        }
        if (slots[best_idx].occupied) {
            key_to_slot.erase(slots[best_idx].key);
            slots[best_idx].occupied = false;
        }
        return best_idx;
    }

    void submit_direct_read(const SlabTensorDesc & desc, int32_t expert_idx, int32_t sidx, int pf_idx) {
        const uint64_t raw_off = desc.file_offset + (uint64_t)expert_idx * (uint64_t)desc.expert_stride;
        const uint64_t al_off  = align_down((size_t)raw_off, SLAB_ALIGN);
        // Handle >4GB offsets cleanly without 32-bit truncation
        const uint64_t al_off64 = raw_off & ~((uint64_t)SLAB_ALIGN - 1ULL);
        const size_t   pad      = (size_t)(raw_off - al_off64);
        const size_t   al_len   = align_up(pad + desc.expert_stride, SLAB_ALIGN);
        (void)al_off;

        auto & slot = slots[sidx];
        slot.occupied  = true;
        slot.key       = ExpertKey{desc.tensor_id, expert_idx};
        slot.data_pad  = pad;
        slot.last_tick = ++tick;
        slot.freq      = 1;
        key_to_slot[slot.key] = sidx;

        auto t0 = std::chrono::steady_clock::now();
#if defined(_WIN32)
        if (pf_idx >= 0) {
            auto & pf = inflight[pf_idx];
            if (pf.active) complete_inflight(pf_idx);
            ResetEvent(pf.evt);
            std::memset(&pf.ov, 0, sizeof(OVERLAPPED));
            pf.ov.Offset     = (DWORD)(al_off64 & 0xFFFFFFFFULL);
            pf.ov.OffsetHigh = (DWORD)(al_off64 >> 32);
            pf.ov.hEvent     = pf.evt;
            pf.key           = slot.key;
            pf.cache_slot    = sidx;
            pf.req_bytes     = al_len;
            pf.t_start       = t0;

            DWORD got = 0;
            BOOL ok = ReadFile(desc.file->handle, slot.base_aligned, (DWORD)al_len, &got, &pf.ov);
            if (ok) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                nvme_read_bytes += al_len;
                nvme_read_ms += ms;
                pf.active = false;
            } else if (GetLastError() == ERROR_IO_PENDING) {
                pf.active = true;
            } else {
                pf.active = false;
            }
        } else {
            OVERLAPPED ov{};
            HANDLE evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ov.Offset     = (DWORD)(al_off64 & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(al_off64 >> 32);
            ov.hEvent     = evt;
            DWORD got = 0;
            BOOL ok = ReadFile(desc.file->handle, slot.base_aligned, (DWORD)al_len, &got, &ov);
            if (!ok && GetLastError() == ERROR_IO_PENDING) {
                WaitForSingleObject(evt, 30000);
                GetOverlappedResult(desc.file->handle, &ov, &got, TRUE);
            }
            CloseHandle(evt);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            nvme_read_bytes += al_len;
            nvme_read_ms += ms;
        }
#else
        (void)pf_idx;
        ssize_t r = ::pread(desc.file->fd, slot.base_aligned, al_len, (off_t)al_off64);
        (void)r;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        nvme_read_bytes += al_len;
        nvme_read_ms += ms;
#endif
    }
};

static SlabEngineState g_slab;

} // namespace

extern "C" {

void ggml_slab_configure(int32_t ram_budget_mb, int32_t max_sys_ram_pct) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.configured_budget_mb = ram_budget_mb;
    g_slab.max_sys_ram_pct = (max_sys_ram_pct >= 20 && max_sys_ram_pct <= 98) ? max_sys_ram_pct : 70;
    g_slab.enabled = (ram_budget_mb != 0);
}

bool ggml_slab_is_enabled(void) {
    return g_slab.enabled;
}

void ggml_slab_reset(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.reset();
}

void * ggml_slab_sentinel_ptr(void) {
    return (void *)&g_slab_sentinel_byte;
}

bool ggml_slab_is_sentinel(const void * ptr) {
    return ptr == (const void *)&g_slab_sentinel_byte;
}

bool ggml_slab_is_tensor(const struct ggml_tensor * tensor) {
    return tensor != nullptr && tensor->data == (void *)&g_slab_sentinel_byte;
}

bool ggml_slab_register_tensor(
        const struct ggml_tensor * tensor,
        const char * file_path,
        uint64_t file_offset,
        size_t expert_stride_bytes,
        int32_t n_experts) {
    if (!tensor || !file_path || expert_stride_bytes == 0 || n_experts <= 0) return false;
    std::lock_guard<std::mutex> lk(g_slab.mtx);

    std::string spath(file_path);
    auto fit = g_slab.open_files.find(spath);
    std::shared_ptr<DirectFile> df;
    if (fit == g_slab.open_files.end()) {
        df = std::make_shared<DirectFile>();
        if (!df->open_direct(spath)) {
            std::fprintf(stderr, "slabllm-engine: ERROR failed to open Direct-I/O handle for '%s'\n", file_path);
            return false;
        }
        g_slab.open_files[spath] = df;
    } else {
        df = fit->second;
    }

    auto desc = std::make_unique<SlabTensorDesc>();
    desc->tensor_id     = g_slab.next_tensor_id++;
    desc->file          = df;
    desc->file_offset   = file_offset;
    desc->expert_stride = expert_stride_bytes;
    desc->n_experts     = n_experts;
    desc->active_ptr    = nullptr;

    g_slab.total_virtual_bytes += (uint64_t)expert_stride_bytes * (uint64_t)n_experts;
    g_slab.tensors[tensor] = std::move(desc);
    return true;
}

void ggml_slab_prefetch_active(
        const struct ggml_tensor * tensor,
        const int64_t * matrix_row_counts,
        int32_t n_experts) {
    if (!tensor || !matrix_row_counts) return;
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return;
    auto & desc = *it->second;

    g_slab.ensure_arena_for_stride(desc.expert_stride);

    int pf_slot = 0;
    for (int32_t e = 0; e < n_experts && pf_slot < SLAB_MAX_INFLIGHT; ++e) {
        if (matrix_row_counts[e] <= 0) continue;
        ExpertKey key{desc.tensor_id, e};
        if (g_slab.key_to_slot.find(key) != g_slab.key_to_slot.end()) {
            continue; // Already resident in RAM cache!
        }
        int32_t sidx = g_slab.pick_victim_slot();
        g_slab.submit_direct_read(desc, e, sidx, pf_slot++);
    }
}

const void * ggml_slab_acquire_expert(
        const struct ggml_tensor * tensor,
        int32_t expert_idx) {
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return nullptr;
    auto & desc = *it->second;

    g_slab.ensure_arena_for_stride(desc.expert_stride);

    ExpertKey key{desc.tensor_id, expert_idx};

    // If an async OVERLAPPED prefetch is in flight for this expert, wait for it to finish
    int pf_idx = g_slab.find_inflight_by_key(key);
    if (pf_idx >= 0) {
        g_slab.complete_inflight(pf_idx);
        g_slab.prefetch_hits++;
        g_slab.cache_misses++;
        auto sit = g_slab.key_to_slot.find(key);
        if (sit != g_slab.key_to_slot.end()) {
            auto & slot = g_slab.slots[sit->second];
            desc.active_ptr = slot.base_aligned + slot.data_pad;
            return desc.active_ptr;
        }
    }

    // Check RAM cache hit
    auto sit = g_slab.key_to_slot.find(key);
    if (sit != g_slab.key_to_slot.end()) {
        auto & slot = g_slab.slots[sit->second];
        slot.last_tick = ++g_slab.tick;
        if (slot.freq < 65535) slot.freq++;
        g_slab.cache_hits++;
        desc.active_ptr = slot.base_aligned + slot.data_pad;
        return desc.active_ptr;
    }

    // Cache miss not prefetched: synchronous Direct-I/O read into victim slot
    g_slab.cache_misses++;
    int32_t sidx = g_slab.pick_victim_slot();
    g_slab.submit_direct_read(desc, expert_idx, sidx, -1);
    auto & slot = g_slab.slots[sidx];
    desc.active_ptr = slot.base_aligned + slot.data_pad;
    return desc.active_ptr;
}

const void * ggml_slab_get_active_ptr(const struct ggml_tensor * tensor) {
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return nullptr;
    return it->second->active_ptr;
}

ggml_slab_stats ggml_slab_get_stats(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    ggml_slab_stats st{};
    st.enabled            = g_slab.enabled;
    st.ram_budget_mb      = g_slab.effective_budget_mb > 0 ? g_slab.effective_budget_mb : g_slab.configured_budget_mb;
    st.ram_used_mb        = g_slab.arena_bytes / (1024.0 * 1024.0);
    st.total_slots        = (int32_t)g_slab.slots.size();
    st.used_slots         = (int32_t)g_slab.key_to_slot.size();
    st.registered_tensors = (int32_t)g_slab.tensors.size();
    st.total_virtual_mb   = g_slab.total_virtual_bytes / (1024.0 * 1024.0);
    st.cache_hits         = g_slab.cache_hits;
    st.cache_misses       = g_slab.cache_misses;
    st.prefetch_hits      = g_slab.prefetch_hits;
    st.nvme_read_bytes    = g_slab.nvme_read_bytes;
    st.nvme_read_ms       = g_slab.nvme_read_ms;
    return st;
}

} // extern "C"
