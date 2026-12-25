// SlabLLM Engine v2.0 — Native NVMe Direct-I/O & Bounded-RAM MoE Expert Slab Cache for ggml
// Ported from Malik Belkacemi's SlabLLM (slab-core async_io.rs + nvme_cache.rs) into ggml-base (MIT License).

#include "ggml-slab.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <pdh.h>
#include <sdkddkver.h>
#if defined(NTDDI_WIN10_CO) && (NTDDI_VERSION >= NTDDI_WIN10_CO)
#include <ioringapi.h>
#define SLAB_HAS_IORING_SDK 1
#else
#define SLAB_HAS_IORING_SDK 0
#endif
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
constexpr int    SLAB_MAX_INFLIGHT = 32; // v3.4: deep NVMe OVERLAPPED queue (QD=K batch submit)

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

#if defined(_WIN32)
struct SlabMemorySample {
    double total = 0, available = 0, modified = 0, pages_input = 0, pages_output = 0;
    bool valid = false;
};

struct SlabMemorySampler {
    HMODULE dll = nullptr;
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER modified = nullptr, pages = nullptr, pages_output = nullptr;
    decltype(&PdhCollectQueryData) collect = nullptr;
    decltype(&PdhGetFormattedCounterValue) format = nullptr;
    decltype(&PdhCloseQuery) close = nullptr;
    SlabMemorySample sample;
    std::chrono::steady_clock::time_point last{};
    bool initialized = false;

    ~SlabMemorySampler() {
        if (query && close) close(query);
        if (dll) FreeLibrary(dll);
    }

    SlabMemorySample read() {
        const auto now = std::chrono::steady_clock::now();
        if (last.time_since_epoch().count() && now - last < std::chrono::milliseconds(250)) return sample;
        last = now;
        sample = {};
        if (!query_os_ram_mb(sample.total, sample.available)) return sample;
        if (!initialized) {
            initialized = true;
            dll = LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!dll) return sample;
            auto open = reinterpret_cast<decltype(&PdhOpenQueryW)>(GetProcAddress(dll, "PdhOpenQueryW"));
            auto add = reinterpret_cast<decltype(&PdhAddEnglishCounterW)>(GetProcAddress(dll, "PdhAddEnglishCounterW"));
            collect = reinterpret_cast<decltype(collect)>(GetProcAddress(dll, "PdhCollectQueryData"));
            format = reinterpret_cast<decltype(format)>(GetProcAddress(dll, "PdhGetFormattedCounterValue"));
            close = reinterpret_cast<decltype(close)>(GetProcAddress(dll, "PdhCloseQuery"));
            if (!open || !add || !collect || !format || !close || open(nullptr, 0, &query) != ERROR_SUCCESS) return sample;
            if (add(query, L"\\Memory\\Modified Page List Bytes", 0, &modified) != ERROR_SUCCESS ||
                add(query, L"\\Memory\\Pages Input/sec", 0, &pages) != ERROR_SUCCESS ||
                add(query, L"\\Memory\\Pages Output/sec", 0, &pages_output) != ERROR_SUCCESS) return sample;
        }
        if (!query || !modified || !pages || !pages_output || !collect || !format || collect(query) != ERROR_SUCCESS) return sample;
        PDH_FMT_COUNTERVALUE m{}, v{}, o{};
        if (format(modified, PDH_FMT_DOUBLE, nullptr, &m) != ERROR_SUCCESS ||
            format(pages, PDH_FMT_DOUBLE, nullptr, &v) != ERROR_SUCCESS ||
            format(pages_output, PDH_FMT_DOUBLE, nullptr, &o) != ERROR_SUCCESS ||
            (m.CStatus != 0 && m.CStatus != 1) || (v.CStatus != 0 && v.CStatus != 1) ||
            (o.CStatus != 0 && o.CStatus != 1)) return sample;
        sample.modified = m.doubleValue / (1024.0 * 1024.0);
        sample.pages_input = std::max(0.0, v.doubleValue);
        sample.pages_output = std::max(0.0, o.doubleValue);
        sample.valid = true;
        return sample;
    }
};

static uint32_t slab_physical_cores();

struct SlabIoWindow {
    std::mutex mutex;
    std::array<double, 64> values{};
    std::array<uint64_t, 64> bytes_ring{};
    std::array<LONGLONG, 64> end_stamps{};
    size_t count = 0, pos = 0;
    double p50 = 0, p95 = 0;
    double baseline_p95_ms = 6.0;
    double fast_ms_limit = 16.0;
    double slow_ms_limit = 30.0;
    double window_bw_mbs = 0.0;
    std::atomic<int> tier{0};
    std::atomic<bool> probed{false};
    std::atomic<int> opened_handles{4};
    LARGE_INTEGER frequency{};
    SlabIoWindow() { QueryPerformanceFrequency(&frequency); }
    LONGLONG stamp() const { LARGE_INTEGER t{}; QueryPerformanceCounter(&t); return t.QuadPart; }
    double elapsed(LONGLONG start) const {
        return frequency.QuadPart && start ? 1000.0 * (stamp() - start) / frequency.QuadPart : 0;
    }
    void set_probe_baseline(double probe_p95, double probe_bw_mbs) {
        std::lock_guard<std::mutex> lock(mutex);
        baseline_p95_ms = std::clamp(probe_p95, 1.0, 15.0);
        fast_ms_limit = std::clamp(std::max(14.0, baseline_p95_ms * 2.2), 14.0, 24.0);
        slow_ms_limit = std::clamp(std::max(25.0, baseline_p95_ms * 3.0), 25.0, 45.0);
        window_bw_mbs = probe_bw_mbs;
        const int init_tier = (probe_p95 <= 12.0 || probe_bw_mbs >= 250.0) ? 0 : (probe_p95 <= 25.0 ? 1 : 2);
        tier.store(init_tier, std::memory_order_relaxed);
    }
    void record(LONGLONG start, uint64_t read_bytes = 0) {
        if (!start || !frequency.QuadPart) return;
        const LONGLONG now_stamp = stamp();
        const double ms = 1000.0 * (now_stamp - start) / frequency.QuadPart;
        std::lock_guard<std::mutex> lock(mutex);
        const size_t idx = pos++ % values.size();
        values[idx] = ms;
        bytes_ring[idx] = read_bytes;
        end_stamps[idx] = now_stamp;
        count = std::min(count + 1, values.size());
        auto sorted = values;
        std::sort(sorted.begin(), sorted.begin() + count);
        p50 = sorted[(count - 1) / 2];
        p95 = sorted[(95 * count + 99) / 100 - 1];
        if (count >= 4) {
            const size_t oldest = count < values.size() ? 0 : (pos % values.size());
            const double span_s = (double)(now_stamp - end_stamps[oldest]) / (double)frequency.QuadPart;
            uint64_t sum_b = 0;
            for (size_t i = 0; i < count; ++i) sum_b += bytes_ring[i];
            if (span_s > 0.0005 && sum_b > 0) {
                window_bw_mbs = ((double)sum_b / (1024.0 * 1024.0)) / span_s;
            }
        }
        if (count >= 8) {
            const int cur = tier.load(std::memory_order_relaxed);
            int next_tier = cur;
            if (p95 > slow_ms_limit && (window_bw_mbs < 250.0 || p95 > 50.0)) {
                next_tier = 2;
            } else if (p95 > fast_ms_limit && window_bw_mbs < 400.0) {
                next_tier = 1;
            } else if (cur == 0 || p95 <= fast_ms_limit * 0.85 ||
                    (window_bw_mbs >= 450.0 && p95 <= slow_ms_limit * 0.9)) {
                next_tier = 0;
            }
            tier.store(next_tier, std::memory_order_relaxed);
        }
    }
    int qd() const { const int t = tier.load(std::memory_order_relaxed); return t == 0 ? 32 : t == 1 ? 8 : 2; }
    int handles() const {
        static const int cores = (int)slab_physical_cores();
        const int t = tier.load(std::memory_order_relaxed);
        return std::min({t == 0 ? 4 : t == 1 ? 2 : 1, cores, opened_handles.load(std::memory_order_relaxed)});
    }
};
static SlabIoWindow g_slab_io;

static uint32_t slab_physical_cores() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (!bytes) return 1;
    std::vector<uint8_t> buf(bytes);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &bytes)) return 1;
    uint32_t count = 0;
    for (DWORD off = 0; off < bytes;) {
        auto * item = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (!item->Size || item->Size > bytes - off) break;
        if (item->Relationship == RelationProcessorCore) ++count;
        off += item->Size;
    }
    return std::max(1u, count);
}
#endif

struct DirectFile {
    std::string path;
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
    std::vector<HANDLE> extra_handles;
    std::atomic<uint32_t> next_index{0};

    HANDLE next_handle() {
        const size_t index = next_index.fetch_add(1, std::memory_order_relaxed) % std::min<size_t>(g_slab_io.handles(), 1 + extra_handles.size());
        return index == 0 ? handle : extra_handles[index - 1];
    }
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
        if (handle == INVALID_HANDLE_VALUE) return false;
        if (!g_slab_io.probed.exchange(true)) {
            LARGE_INTEGER size{};
            constexpr size_t PROBE_BYTES = 64 * 1024;
            size_t probe_len = PROBE_BYTES;
            if (GetFileSizeEx(handle, &size) && size.QuadPart < (LONGLONG)PROBE_BYTES) {
                probe_len = SLAB_ALIGN;
            }
            void * buf = VirtualAlloc(nullptr, probe_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            std::array<double, 32> times{};
            int n = 0;
            double sum_ms = 0.0;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
            if (buf && event && size.QuadPart >= (LONGLONG)probe_len) {
                const uint64_t blocks = (uint64_t)size.QuadPart / probe_len;
                uint64_t rng = 0x9E3779B97F4A7C15ULL;
                while (n < 32 && std::chrono::steady_clock::now() < deadline) {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    const uint64_t off = (rng % blocks) * probe_len;
                    OVERLAPPED ov{};
                    ov.Offset = (DWORD)off; ov.OffsetHigh = (DWORD)(off >> 32); ov.hEvent = event;
                    ResetEvent(event);
                    DWORD got = 0;
                    const LONGLONG start = g_slab_io.stamp();
                    BOOL ok = ReadFile(handle, buf, (DWORD)probe_len, &got, &ov);
                    if (!ok && GetLastError() == ERROR_IO_PENDING) {
                        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                            deadline - std::chrono::steady_clock::now()).count();
                        if (left > 0 && WaitForSingleObject(event, (DWORD)left) == WAIT_OBJECT_0) {
                            ok = GetOverlappedResult(handle, &ov, &got, FALSE);
                        } else {
                            CancelIoEx(handle, &ov);
                            GetOverlappedResult(handle, &ov, &got, TRUE);
                            break;
                        }
                    }
                    if (!ok || got != probe_len) break;
                    const double dt = g_slab_io.elapsed(start);
                    times[n++] = dt;
                    sum_ms += dt;
                }
            }
            if (event) CloseHandle(event);
            if (buf) VirtualFree(buf, 0, MEM_RELEASE);
            if (n) {
                std::sort(times.begin(), times.begin() + n);
                const double p95 = times[(95 * n + 99) / 100 - 1];
                const double bw_mbs = sum_ms > 0.01 ? (((double)n * (double)probe_len) / (1024.0 * 1024.0)) / (sum_ms / 1000.0) : 0.0;
                g_slab_io.set_probe_baseline(p95, bw_mbs);
                std::fprintf(stderr, "[SLAB_V42_PROBE] samples=%d p95_ms=%.3f bw_mbs=%.1f tier=%d fast_lim_ms=%.1f slow_lim_ms=%.1f\n",
                    n, p95, bw_mbs, g_slab_io.tier.load(std::memory_order_relaxed),
                    g_slab_io.fast_ms_limit, g_slab_io.slow_ms_limit);
            } else {
                std::fprintf(stderr, "[SLAB_V42_PROBE] samples=0\n");
            }
        }
        // Independent read-only overlapped handles, bounded by physical cores.
        const uint32_t count = std::min(4u, slab_physical_cores());
        for (uint32_t i = 1; i < count; ++i) {
            HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h == INVALID_HANDLE_VALUE) break;
            extra_handles.push_back(h);
        }
        const int opened = 1 + (int)extra_handles.size();
        int previous = g_slab_io.opened_handles.load(std::memory_order_relaxed);
        while (opened < previous && !g_slab_io.opened_handles.compare_exchange_weak(previous, opened)) {}
        return true;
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

    size_t handle_count() const {
#if defined(_WIN32)
        return (handle != INVALID_HANDLE_VALUE ? 1 : 0) + extra_handles.size();
#else
        return fd >= 0 ? 1 : 0;
#endif
    }

    ~DirectFile() {
#if defined(_WIN32)
        for (HANDLE h : extra_handles) CloseHandle(h);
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

constexpr int SLAB_ROUTE_MAX = 16;
constexpr int SLAB_TRANSITIONS = 16;
struct RouteTransition {
    int32_t expert = -1;
    uint16_t count = 0;
};
using RouteRow = std::array<RouteTransition, SLAB_TRANSITIONS>;

struct ProjectionGroup {
    ProjectionGroup * next = nullptr;
    std::vector<RouteRow> transitions;
    std::vector<uint32_t> transition_obs;
    std::array<int32_t, SLAB_ROUTE_MAX> prior_route{};
    int prior_count = 0;
    std::vector<uint32_t> route_freq;
    std::vector<uint64_t> route_tick;
    void note_transition_from(int from, int n) {
        if (from < 0 || from >= n) return;
        if (transition_obs.size() != (size_t)n) transition_obs.assign(n, 0);
        if (transitions.size() != (size_t)n) transitions.assign(n, RouteRow{});
        if (transition_obs[from] >= UINT16_MAX) {
            transition_obs[from] >>= 1;
            for (auto & entry : transitions[from]) entry.count >>= 1;
        }
        ++transition_obs[from];
    }
    void observe(int from, int to, int n) {
        if (from < 0 || from >= n || to < 0 || to >= n) return;
        if (transitions.size() != (size_t)n) transitions.assign(n, RouteRow{});
        auto & row = transitions[from];
        int empty_idx = -1;
        for (int i = 0; i < SLAB_TRANSITIONS; ++i) {
            if (row[i].expert == to) {
                if (row[i].count == UINT16_MAX) {
                    for (auto & entry : row) entry.count >>= 1;
                    if (from < (int)transition_obs.size()) transition_obs[from] = std::max(1u, transition_obs[from] >> 1);
                }
                ++row[i].count;
                return;
            }
            if (empty_idx < 0 && (row[i].expert < 0 || row[i].count == 0)) empty_idx = i;
        }
        if (empty_idx >= 0) {
            row[empty_idx] = {to, 1};
            return;
        }
        // Misra-Gries decrement: guarantees entry.count never overestimates true co-occurrence.
        int freed = -1;
        for (int i = 0; i < SLAB_TRANSITIONS; ++i) {
            if (row[i].count > 0) --row[i].count;
            if (row[i].count == 0) {
                row[i].expert = -1;
                if (freed < 0) freed = i;
            }
        }
        if (freed >= 0) row[freed] = {to, 1};
    }
    uint32_t up = UINT32_MAX, gate = UINT32_MAX, down = UINT32_MAX, fused = UINT32_MAX;
    uint8_t  prepared = 0, done = 0; // projections of the current layer already started / finished

    uint8_t bit(uint32_t id) const {
        if (id == UINT32_MAX) return 0;
        return id == up ? 1 : id == gate ? 2 : id == down ? 4 : id == fused ? 8 : 0;
    }

    bool contains(uint32_t id) const {
        return id != UINT32_MAX && (id == up || id == gate || id == down || id == fused);
    }
    bool complete() const {
        return down != UINT32_MAX && (fused != UINT32_MAX || up != UINT32_MAX);
    }
};

static bool slab_xpf_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("SLABLLM_XPF");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

struct SlabTensorDesc {
    ProjectionGroup * group = nullptr;
    uint32_t tensor_id = 0;
    std::string name;
    std::shared_ptr<DirectFile> file;
    uint64_t file_offset = 0;
    size_t   expert_stride = 0;
    int32_t  n_experts = 0;
    int32_t  layer_index = -1;
    const void * active_ptr = nullptr;
    bool has_repacked = false;
    // Task 2: per-layer/tensor telemetry
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t prefetch_hits = 0;
    uint64_t evictions = 0;
    uint64_t bytes_read = 0;
    double   io_wait_ms = 0.0;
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
        // The MSVC STL keeps only the low bits of the hash. A plain shift put every tensor in the same
        // n_expert buckets and turned each lookup into a walk over ~n_tensors nodes, on every expert op.
        const uint64_t v = (static_cast<uint64_t>(k.tensor_id) << 32) | static_cast<uint32_t>(k.expert_idx);
        return static_cast<size_t>((v * 0x9E3779B97F4A7C15ULL) >> 32);
    }
};

struct CacheSlot {
    bool      occupied = false;
    uint8_t   is_repacked = 0;        // v3.4: 1 if repacked in-place for active ggml-cpu-*.dll traits
    ExpertKey key{0, -1};
    uint8_t * base_aligned = nullptr; // 4KB-aligned buffer inside arena
    size_t    data_pad = 0;           // offset inside base_aligned where expert bytes begin
    uint64_t  last_tick = 0;
    double    gate_mass = 0.0;
    uint64_t  gate_mass_tick = 0;
    uint32_t  freq = 0;
    uint32_t  pool_id = 0;
    bool      lookahead = false;
    bool      repacking = false;
    uint8_t   is_inflight = 0;        // v3.5-step1: O(1) inflight flag
    bool      fresh = false;          // read from NVMe, not used yet: its first use counts as a miss
    bool      touched = false;        // its pages are backed by physical memory
    bool      locked = false;
    bool      parked = false;         // taken out of service to respect the RAM cap
    bool      prefill_insert = false; // inserted during prefill: ClassLRU evicts these first
};

struct PrefetchSlot {
    bool      active = false;
    bool      failed = false;
    ExpertKey key{0, -1};
    int32_t   cache_slot = -1;
    uint64_t  req_bytes = 0;
    size_t    min_bytes = 0;
    std::chrono::steady_clock::time_point t_start;
#if defined(_WIN32)
    LONGLONG qpc_start = 0;
#endif
#if defined(_WIN32)
    OVERLAPPED ov{};
    HANDLE     evt = nullptr;
    HANDLE     file_handle = INVALID_HANDLE_VALUE;
#endif
};

static bool slab_inject_io_fail() {
    static const bool enabled = []() {
        const char * env = std::getenv("SLABLLM_INJECT_IO_FAIL");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return enabled;
}

static bool slab_rotate_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("SLABLLM_REPACK_ROTATE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

struct SlabEngineState {
    std::mutex mtx;
    bool    enabled = false;
    bool    no_repack = false;
    std::string detected_arch;
    bool auto_mode = false, lazy_ple_enabled = false, mtp_detected = false, mtp_enabled = false;
    int32_t configured_budget_mb = 0;
    int32_t max_sys_ram_pct = 75;
    int32_t effective_budget_mb = 0;
    bool large_mmap_tensor = false;
    uint32_t layer_count = 0;

    std::unordered_map<std::string, std::shared_ptr<DirectFile>> open_files;
    std::unordered_map<const struct ggml_tensor *, std::unique_ptr<SlabTensorDesc>> tensors;
    uint32_t next_tensor_id = 1;
    uint64_t total_virtual_bytes = 0;

    // Fixed-size / multi-size-class aligned slab arena
    struct SizeClassPool {
        size_t slot_bytes = 0;
        size_t slot_begin = 0;
        size_t slot_end   = 0;
        std::vector<int32_t> free_slots;
        uint64_t last_decay = 0;
        uint8_t * spare = nullptr;
        bool spare_busy = false;
    };
    uint8_t * arena = nullptr;
    size_t    arena_bytes = 0;
    size_t    slot_bytes_aligned = 0;
    uint8_t * repack_scratch = nullptr; // v3.4: pre-allocated 4KB-aligned scratch for repack-at-admission
    size_t    repack_scratch_bytes = 0;
    std::vector<SizeClassPool> pools;
    std::unordered_map<size_t, uint32_t> stride_to_pool;
    std::vector<CacheSlot> slots;
    std::unordered_map<ExpertKey, int32_t, ExpertKeyHash> key_to_slot;
    uint64_t tick = 0;
    uint64_t token_step = 0;
    int32_t  last_layer_seen = -1;

    // Honest union NVMe busy-time tracker (wall-clock intervals with >=1 read in flight)
    int32_t io_active_count = 0;
    std::chrono::steady_clock::time_point io_busy_t0;
    double  nvme_busy_ms = 0.0;

    void io_begin() {
        if (io_active_count == 0) {
            io_busy_t0 = std::chrono::steady_clock::now();
        }
        io_active_count++;
    }

    void io_end() {
        if (io_active_count > 0) {
            io_active_count--;
            if (io_active_count == 0) {
                nvme_busy_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - io_busy_t0).count();
            }
        }
    }

    uint32_t pool_for_stride(size_t expert_stride) const {
        const size_t needed = align_up(expert_stride + 2 * SLAB_ALIGN, SLAB_ALIGN);
        auto it = stride_to_pool.find(needed);
        return (it != stride_to_pool.end()) ? it->second : 0u;
    }

    // Async OVERLAPPED / IoRing prefetch slots (up to SLAB_MAX_INFLIGHT)
    PrefetchSlot inflight[SLAB_MAX_INFLIGHT];
    int io_room() const {
#if defined(_WIN32)
        int active = 0;
        for (const auto & pf : inflight) if (pf.active) ++active;
        return std::max(0, g_slab_io.qd() - active);
#else
        return SLAB_MAX_INFLIGHT;
#endif
    }
#if defined(_WIN32)
    HANDLE sync_evt = nullptr; // v2.3: reused persistent event for sync misses (avoids CreateEvent/CloseHandle storm)
    size_t locked_bytes = 0;   // v2.4: VirtualLock hot-tier pinned bytes
#if SLAB_HAS_IORING_SDK
    HMODULE h_kernelbase = nullptr;
    HIORING ioring = nullptr;
    bool    ioring_ready = false;
    uint32_t ioring_depth = 0;
    bool    ioring_pending_submit = false;
    uint32_t ioring_queued = 0;
    using fn_QueryIoRingCapabilities_t = HRESULT (WINAPI *)(IORING_CAPABILITIES *);
    using fn_CreateIoRing_t             = HRESULT (WINAPI *)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING *);
    using fn_CloseIoRing_t              = HRESULT (WINAPI *)(HIORING);
    using fn_BuildIoRingReadFile_t      = HRESULT (WINAPI *)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS);
    using fn_SubmitIoRing_t             = HRESULT (WINAPI *)(HIORING, UINT32, UINT32, UINT32 *);
    using fn_PopIoRingCompletion_t      = HRESULT (WINAPI *)(HIORING, IORING_CQE *);
    fn_QueryIoRingCapabilities_t p_QueryIoRingCapabilities = nullptr;
    fn_CreateIoRing_t            p_CreateIoRing = nullptr;
    fn_CloseIoRing_t             p_CloseIoRing = nullptr;
    fn_BuildIoRingReadFile_t     p_BuildIoRingReadFile = nullptr;
    fn_SubmitIoRing_t            p_SubmitIoRing = nullptr;
    fn_PopIoRingCompletion_t     p_PopIoRingCompletion = nullptr;
    bool    inflight_is_ioring[SLAB_MAX_INFLIGHT]{};

    bool init_ioring() {
        if (ioring_ready) return true;
        if (!h_kernelbase) h_kernelbase = GetModuleHandleW(L"KernelBase.dll");
        if (!h_kernelbase) h_kernelbase = LoadLibraryW(L"KernelBase.dll");
        if (!h_kernelbase) return false;
        p_QueryIoRingCapabilities = (fn_QueryIoRingCapabilities_t)GetProcAddress(h_kernelbase, "QueryIoRingCapabilities");
        p_CreateIoRing            = (fn_CreateIoRing_t)GetProcAddress(h_kernelbase, "CreateIoRing");
        p_CloseIoRing             = (fn_CloseIoRing_t)GetProcAddress(h_kernelbase, "CloseIoRing");
        p_BuildIoRingReadFile     = (fn_BuildIoRingReadFile_t)GetProcAddress(h_kernelbase, "BuildIoRingReadFile");
        p_SubmitIoRing            = (fn_SubmitIoRing_t)GetProcAddress(h_kernelbase, "SubmitIoRing");
        p_PopIoRingCompletion     = (fn_PopIoRingCompletion_t)GetProcAddress(h_kernelbase, "PopIoRingCompletion");
        if (!p_QueryIoRingCapabilities || !p_CreateIoRing || !p_CloseIoRing ||
            !p_BuildIoRingReadFile || !p_SubmitIoRing || !p_PopIoRingCompletion) {
            return false;
        }
        IORING_CAPABILITIES caps{};
        if (FAILED(p_QueryIoRingCapabilities(&caps)) || caps.MaxVersion < IORING_VERSION_1) {
            return false;
        }
        IORING_CREATE_FLAGS flags{};
        flags.Required = IORING_CREATE_REQUIRED_FLAGS_NONE;
        flags.Advisory = IORING_CREATE_SKIP_BUILDER_PARAM_CHECKS;
        IORING_VERSION ver = caps.MaxVersion;
        const uint32_t slots = std::min<uint32_t>(SLAB_MAX_INFLIGHT,
            std::min(std::max(4u, slab_physical_cores() * 4), (uint32_t)std::max(4, effective_budget_mb / 64)));
        uint32_t depth = 8;
        while (depth < 2 * slots) depth *= 2;
        if (FAILED(p_CreateIoRing(ver, flags, depth, depth, &ioring)) || !ioring) {
            if (FAILED(p_CreateIoRing(IORING_VERSION_1, flags, depth, depth, &ioring)) || !ioring) {
                ioring = nullptr;
                return false;
            }
        }
        ioring_depth = depth;
        ioring_ready = true;
        return true;
    }

    void close_ioring() {
        if (ioring && p_CloseIoRing) {
            p_CloseIoRing(ioring);
        }
        ioring = nullptr;
        ioring_ready = false;
        ioring_depth = 0;
        ioring_pending_submit = false;
        ioring_queued = 0;
        std::memset(inflight_is_ioring, 0, sizeof(inflight_is_ioring));
    }

    void flush_ioring_submit() {
        if (ioring_ready && ioring_pending_submit) {
            UINT32 submitted = 0;
            p_SubmitIoRing(ioring, 0, 0, &submitted);
            ioring_pending_submit = false;
        }
    }

    void invalidate_slot(int32_t sidx, bool recycle = true) {
        if (sidx < 0 || (size_t)sidx >= slots.size()) return;
        if (slots[sidx].occupied) {
            auto kit = key_to_slot.find(slots[sidx].key);
            if (kit != key_to_slot.end() && kit->second == sidx) {
                key_to_slot.erase(kit);
            }
            slots[sidx].occupied = false;
            const uint32_t pid = slots[sidx].pool_id;
            if (recycle && pid < pools.size()) pools[pid].free_slots.push_back(sidx);
        }
        slots[sidx].is_inflight = 0;   // v3.5-step1
    }

    void finish_ioring_cqe(const IORING_CQE & cqe) {
        int idx = (int)cqe.UserData;
        if (idx >= 0 && idx < SLAB_MAX_INFLIGHT && inflight[idx].active && inflight_is_ioring[idx]) {
            auto & pf = inflight[idx];
            g_slab_io.record(pf.qpc_start, pf.req_bytes);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf.t_start).count();
            const bool ok = SUCCEEDED(cqe.ResultCode) && (size_t)cqe.Information >= pf.min_bytes && !slab_inject_io_fail();
            if (!ok) {
                std::fprintf(stderr, "slabllm-engine: ERROR IoRing read failed (hr=0x%08lx bytes=%zu min=%zu)\n",
                    (unsigned long)cqe.ResultCode, (size_t)cqe.Information, pf.min_bytes);
                invalidate_slot(pf.cache_slot);
                pf.failed = true;
            } else {
                nvme_read_bytes += pf.req_bytes;
                nvme_read_ms += ms;
                auto dit = tid_to_desc.find(pf.key.tensor_id);
                if (dit != tid_to_desc.end()) {
                    dit->second->bytes_read += pf.req_bytes;
                    dit->second->io_wait_ms += ms;
                }
                pf.failed = false;
            }
            pf.active = false;
            io_end();
            if (pf.cache_slot >= 0 && (size_t)pf.cache_slot < slots.size()) slots[pf.cache_slot].is_inflight = 0;  // v3.5-step1
            inflight_is_ioring[idx] = false;
            if (ioring_queued > 0) ioring_queued--;
        }
    }

    void reap_ioring_completions(bool wait_one) {
        if (!ioring_ready) return;
        flush_ioring_submit();
        IORING_CQE cqe{};
        bool got_any = false;
        while (p_PopIoRingCompletion(ioring, &cqe) == S_OK) {
            got_any = true;
            finish_ioring_cqe(cqe);
        }
        if (!got_any && wait_one && ioring_queued > 0) {
            UINT32 sub = 0;
            HRESULT hr = p_SubmitIoRing(ioring, 1, 5000, &sub);
            while (p_PopIoRingCompletion(ioring, &cqe) == S_OK) {
                got_any = true;
                finish_ioring_cqe(cqe);
            }
            // A wait timeout does not complete the kernel reads. Keep their buffers pinned
            // until a CQE arrives or the ring is closed.
            if (!got_any && FAILED(hr) && hr != HRESULT_FROM_WIN32(WAIT_TIMEOUT) &&
                    hr != HRESULT_FROM_WIN32(ERROR_TIMEOUT)) {
                std::fprintf(stderr, "slabllm-engine: ERROR SubmitIoRing wait failed (hr=0x%08lx)\n", (unsigned long)hr);
            }
        }
    }
#endif
#endif
    // v2.3: active-layer pin snapshot so synchronous misses in acquire_expert never evict current layer
    std::unordered_map<std::string, ProjectionGroup> projection_groups;
    const ProjectionGroup * last_pin_group = nullptr;
    uint64_t xpf_submitted = 0;
    uint64_t lookahead_submitted = 0, lookahead_hits = 0;
    uint64_t prefill_bypasses = 0;
    uint64_t classlru_protections = 0;
    uint64_t gate_mass_evictions = 0;
    uint64_t late_layer_protections = 0;
    uint64_t wave_prefill_dedups = 0;
    bool     evict_classlru = true;
    bool     idle_released = false;
    bool     warm_loaded = false;
    std::string warm_profile_path;
    std::string model_path_hint;
    ProjectionGroup * last_route_group = nullptr;
    std::array<int32_t, SLAB_ROUTE_MAX> last_route_experts{};
    int last_route_count = 0;
    void note_lookahead_hit(CacheSlot & slot) {
        if (slot.lookahead) { ++lookahead_hits; slot.lookahead = false; }
    }
    uint32_t last_pin_tid = UINT32_MAX;
    int32_t  last_pin_current = -1;          // expert being computed
    std::vector<int64_t> group_pin_counts;   // routed experts of the layer, shared by its projections
    const ProjectionGroup * last_prepared_group = nullptr;
    std::vector<int64_t> last_pin_counts;
    // v2.5: SP-MoE layer N+1 lookahead prefetch + adaptive IO selection (OVERLAPPED vs IoRing)
    std::vector<SlabTensorDesc *> tensor_order;
    int io_mode_override = 0; // 0=auto, 1=overlapped, 2=ioring
    bool use_ioring_for_arena = false;

    std::unordered_map<uint32_t, SlabTensorDesc *> tid_to_desc;
    // Telemetry
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t prefetch_hits = 0;
    uint64_t total_evictions = 0;
    uint64_t nvme_read_bytes = 0;
    double   nvme_read_ms = 0.0;
    // v3.5-step1 profiling timers (cumulative)
    double   prof_victim_ms = 0.0;
    double   prof_repack_ms = 0.0;
    double   prof_io_wait_ms = 0.0;
    double   prof_prepare_ms = 0.0;
    std::atomic<uint64_t> prof_moe_op_us{0};
    // raw_deferred: resident raw experts sent back to the repack pass. raw_computes: experts computed in a
    // layout whose float order differs from stock, must stay 0. raw_kernel_computes: raw but bit-exact kernel.
    uint64_t raw_deferred = 0;
#if defined(_WIN32)
    SlabMemorySampler memory_sampler;
    std::chrono::steady_clock::time_point last_telemetry{};
#endif
    uint64_t elastic_yields = 0;
    uint64_t ram_trims = 0;      // slots given back to the OS since load
    int32_t  parked_slots = 0;
    std::chrono::steady_clock::time_point last_ram_check{};
    std::chrono::steady_clock::time_point last_proactive_yield{};
    std::chrono::steady_clock::time_point last_lock_refresh{};
    std::atomic<uint64_t> raw_computes{0};
    std::atomic<uint64_t> raw_kernel_computes{0};
    std::atomic<uint64_t> fused_pairs{0};

    void count_use(SlabTensorDesc & desc, CacheSlot & slot) {
        if (slot.fresh) {
            slot.fresh = false;
            ++cache_misses; ++prefetch_hits;
            ++desc.misses;  ++desc.prefetch_hits;
        } else {
            ++cache_hits;
            ++desc.hits;
        }
    }

    double decayed_gate_mass(const CacheSlot & slot) const {
        const uint64_t age = token_step >= slot.gate_mass_tick ? (token_step - slot.gate_mass_tick) : 0;
        return slot.gate_mass * std::exp2(-(double)age / 64.0);
    }

    void note_route(CacheSlot & slot, double routing_weight) {
        slot.gate_mass = decayed_gate_mass(slot) + std::max(1.0, routing_weight);
        slot.gate_mass_tick = token_step;
    }

    void free_arena() {
        // v3.5-step1: dump cumulative profiling timers at teardown (end of run)
        if (prof_victim_ms > 0.0 || prof_repack_ms > 0.0 || prof_io_wait_ms > 0.0) {
            std::fprintf(stderr, "[SLAB_PROF] victim_ms=%.1f repack_ms=%.1f io_wait_ms=%.1f\n",
                prof_victim_ms, prof_repack_ms, prof_io_wait_ms);
        }
        drain_all_inflight();
#if defined(_WIN32)
        drain_all_inflight();
#if SLAB_HAS_IORING_SDK
        close_ioring();
#endif
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (inflight[i].evt) {
                CloseHandle(inflight[i].evt);
                inflight[i].evt = nullptr;
            }
        }
        if (sync_evt) {
            CloseHandle(sync_evt);
            sync_evt = nullptr;
        }
        if (arena) {
            for (auto & slot : slots) {
                if (slot.locked) VirtualUnlock(slot.base_aligned, pools[slot.pool_id].slot_bytes);
            }
            locked_bytes = 0;
            VirtualFree(arena, 0, MEM_RELEASE);
            arena = nullptr;
        }
        if (repack_scratch) {
            VirtualFree(repack_scratch, 0, MEM_RELEASE);
            repack_scratch = nullptr;
            repack_scratch_bytes = 0;
        }
#else
        if (arena) {
            std::free(arena);
            arena = nullptr;
        }
        if (repack_scratch) {
            std::free(repack_scratch);
            repack_scratch = nullptr;
            repack_scratch_bytes = 0;
        }
#endif
        arena_bytes = 0;
        slot_bytes_aligned = 0;
        pools.clear();
        stride_to_pool.clear();
        slots.clear();
        key_to_slot.clear();
        parked_slots = 0;
        io_active_count = 0;
    }

    void reset() {
        last_prepared_group = nullptr;
        last_pin_group = nullptr;
        projection_groups.clear();
        xpf_submitted = 0;
        lookahead_submitted = lookahead_hits = 0;
        prefill_bypasses = 0;
        classlru_protections = 0;
        gate_mass_evictions = 0;
        late_layer_protections = 0;
        wave_prefill_dedups = 0;
        idle_released = false;
        warm_loaded = false;
        large_mmap_tensor = false;
        last_route_group = nullptr;
        last_route_count = 0;
        free_arena();
        tensors.clear();
        open_files.clear();
        tensor_order.clear();
        tid_to_desc.clear();
        next_tensor_id = 1;
        total_virtual_bytes = 0;
        layer_count = 0;
        tick = 0;
        token_step = 0;
        last_layer_seen = -1;
        cache_hits = 0;
        cache_misses = 0;
        prefetch_hits = 0;
        total_evictions = 0;
        nvme_read_bytes = 0;
        nvme_read_ms = 0.0;
        nvme_busy_ms = 0.0;
        prof_victim_ms = 0.0;
        prof_repack_ms = 0.0;
        prof_io_wait_ms = 0.0;
        prof_prepare_ms = 0.0;
        prof_moe_op_us = 0;
        raw_deferred = 0;
        ram_trims = 0;
        elastic_yields = 0;
        last_proactive_yield = {};
        last_lock_refresh = {};
        raw_computes = 0;
        raw_kernel_computes = 0;
        fused_pairs = 0;
        io_active_count = 0;
    }

    static constexpr size_t MIN_SLOTS_PER_CLASS = 4;

    long compute_reserve_mb(double tot_mb) const {
        static const long env_reserve = []() -> long {
            if (const char * value = std::getenv("SLABLLM_RESERVE_MB")) {
                char * end = nullptr;
                const long parsed = std::strtol(value, &end, 10);
                if (end != value && *end == '\0') {
                    return std::clamp(parsed, 512L, 4096L);
                }
                std::fprintf(stderr, "slabllm-engine: invalid reserve, using 1024 MiB\n");
            }
            return 1024L;
        }();
        long reserve_mb = std::max(env_reserve, (long)std::ceil(std::max(512.0, tot_mb * 0.05)));
        if (large_mmap_tensor) reserve_mb += 512;
        return reserve_mb;
    }

    // MiB the arena may take without pushing the system above the RAM cap. Negative if RAM cannot be queried.
    double ram_headroom_mb(double & tot_mb, double & used_mb, double & cap_mb, long & reserve_mb) const {
        double avail_mb = 0.0;
        if (!query_os_ram_mb(tot_mb, avail_mb)) {
            reserve_mb = 1024;
            return -1.0;
        }
        reserve_mb = compute_reserve_mb(tot_mb);
        used_mb = std::max(0.0, tot_mb - avail_mb);
        cap_mb = tot_mb * (std::clamp(max_sys_ram_pct, 0, 90) / 100.0);
        return std::max(0.0, cap_mb - used_mb - reserve_mb);
    }

    size_t min_arena_bytes() const {
        std::vector<size_t> seen;
        size_t sum = 0;
        for (const auto * d : tensor_order) {
            const size_t sb = align_up(d->expert_stride + 2 * SLAB_ALIGN, SLAB_ALIGN);
            if (std::find(seen.begin(), seen.end(), sb) != seen.end()) continue;
            seen.push_back(sb);
            sum += sb * MIN_SLOTS_PER_CLASS;
        }
        return sum;
    }

    void emit_v50_line(double pages_input, double pages_output, double modified, int counters_valid) {
#if defined(_WIN32)
        std::lock_guard<std::mutex> io_lock(g_slab_io.mutex);
        const int tier = g_slab_io.tier.load(std::memory_order_relaxed);
        const double rate = cache_hits + cache_misses ? (double)cache_hits / (cache_hits + cache_misses) : 0;
        std::fprintf(stderr, "[SLAB_V50] p50_ms=%.3f p95_ms=%.3f io_tier=%s active_handles=%d pages_input_s=%.1f pages_output_s=%.1f modified_mb=%.1f elastic_yields=%llu hit_rate=%.3f counters_valid=%d repack_ms=%.1f raw_computes=%llu prefill_bypasses=%llu classlru_protections=%llu gate_mass_evictions=%llu late_layer_protections=%llu wave_prefill_dedups=%llu lookahead_submitted=%llu lookahead_hits=%llu\n",
            g_slab_io.p50, g_slab_io.p95, tier == 0 ? "FAST" : tier == 1 ? "MODERATE" : "SLOW",
            g_slab_io.handles(), pages_input, pages_output, modified, (unsigned long long)elastic_yields, rate,
            counters_valid, prof_repack_ms, (unsigned long long)raw_computes.load(std::memory_order_relaxed),
            (unsigned long long)prefill_bypasses, (unsigned long long)classlru_protections,
            (unsigned long long)gate_mass_evictions, (unsigned long long)late_layer_protections,
            (unsigned long long)wave_prefill_dedups,
            (unsigned long long)lookahead_submitted, (unsigned long long)lookahead_hits);
#else
        (void)pages_input; (void)pages_output; (void)modified; (void)counters_valid;
#endif
    }

    std::string resolve_warm_path() const {
        if (warm_profile_path == "off") return {};
        if (!warm_profile_path.empty()) return warm_profile_path;
        if (model_path_hint.empty()) return {};
        return model_path_hint + ".slabwarm";
    }

    // Runs before any expert pointer of the layer is handed out. Above the cap: stop growing, then give the
    // coldest slots back to the OS. Well below it: put them back in service.
    void follow_ram_cap() {
#if defined(_WIN32)
        const auto now = std::chrono::steady_clock::now();
        if (now - last_ram_check < std::chrono::milliseconds(250)) return;
        last_ram_check = now;
        static const double test_cap = [] { // test hook: pretend the cap is lower than configured
            const char * v = std::getenv("SLABLLM_TRIM_CAP_PCT");
            return v ? std::atof(v) : 0.0;
        }();
        double tot_mb = 0.0, avail_mb = 0.0;
        if (!arena) return;
        const auto sample = memory_sampler.read();
        tot_mb = sample.total; avail_mb = sample.available;
        if (tot_mb <= 0) return;
        const long reserve = compute_reserve_mb(tot_mb);
        const double cap_pct  = test_cap > 0.0 ? test_cap : (double)std::clamp(max_sys_ram_pct, 0, 90);
        const double used_pct = 100.0 * (1.0 - avail_mb / tot_mb);
        const double pct_bytes = tot_mb * 1024.0 * 1024.0 / 100.0;
        if (!last_telemetry.time_since_epoch().count() || now - last_telemetry >= std::chrono::seconds(5)) {
            last_telemetry = now;
            emit_v50_line(sample.pages_input, sample.pages_output, sample.modified, (int)sample.valid);
        }
        const bool hard_cap_pressure = used_pct >= cap_pct - 0.8;
        const bool proactive_threshold = used_pct >= cap_pct - 2.0;
        const bool proactive_cooldown_ready = !last_proactive_yield.time_since_epoch().count() ||
            now - last_proactive_yield >= std::chrono::milliseconds(1500);
        const bool proactive_pressure = proactive_threshold && proactive_cooldown_ready;
        const bool paging_pressure = sample.valid && used_pct >= cap_pct - 5.0 && sample.pages_output > 1000;
        const bool pressure = hard_cap_pressure || proactive_pressure || avail_mb < reserve || paging_pressure;
        const bool can_lock = sample.valid && used_pct <= cap_pct - 3.0 && avail_mb >= reserve + 2048 &&
            sample.modified < 512 && sample.pages_output < 200;
        if (!can_lock) {
            if (locked_bytes > 0) {
                for (auto & slot : slots) {
                    if (slot.locked) {
                        VirtualUnlock(slot.base_aligned, pools[slot.pool_id].slot_bytes);
                        slot.locked = false;
                    }
                }
                locked_bytes = 0;
            }
        } else if (!pressure && (!last_lock_refresh.time_since_epoch().count() ||
                now - last_lock_refresh >= std::chrono::seconds(2))) {
            last_lock_refresh = now;
            const size_t cap = std::min<size_t>(512ULL << 20, locked_bytes + (size_t)std::max(0.0,
                std::min(((cap_pct - 3.0) - used_pct) * pct_bytes, (avail_mb - reserve - 2048) * 1048576.0)));
            std::vector<size_t> hot;
            for (size_t i = 0; i < slots.size(); ++i) {
                const auto & slot = slots[i];
                if (slot.occupied && slot.touched && !slot.is_inflight && !slot.repacking) hot.push_back(i);
            }
            std::sort(hot.begin(), hot.end(), [&](size_t a, size_t b) {
                return slots[a].freq != slots[b].freq ? slots[a].freq > slots[b].freq :
                    slots[a].last_tick > slots[b].last_tick;
            });
            std::vector<uint8_t> wanted(slots.size(), 0);
            size_t selected = 0;
            for (size_t i : hot) {
                const size_t bytes = pools[slots[i].pool_id].slot_bytes;
                if (bytes <= cap - selected) { wanted[i] = 1; selected += bytes; }
            }
            for (size_t i = 0; i < slots.size(); ++i) {
                auto & slot = slots[i];
                if (slot.locked && !wanted[i]) {
                    const size_t bytes = pools[slot.pool_id].slot_bytes;
                    VirtualUnlock(slot.base_aligned, bytes);
                    slot.locked = false;
                    locked_bytes -= bytes;
                }
            }
            for (size_t i : hot) {
                auto & slot = slots[i];
                const size_t bytes = pools[slot.pool_id].slot_bytes;
                if (wanted[i] && !slot.locked && VirtualLock(slot.base_aligned, bytes)) {
                    slot.locked = true;
                    locked_bytes += bytes;
                }
            }
        }
        if (pressure) {
            struct Cold { int64_t score; int32_t slot; };
            std::vector<Cold> cold;
            std::vector<size_t> in_service(pools.size(), 0);
            for (size_t p = 0; p < pools.size(); ++p) {
                for (size_t i = pools[p].slot_begin; i < pools[p].slot_end; ++i) {
                    if (!slots[i].parked) ++in_service[p];
                }
            }
            for (size_t p = 0; p < pools.size(); ++p) {
                for (size_t i = pools[p].slot_begin; i < pools[p].slot_end; ++i) {
                    auto & s = slots[i];
                    if (s.parked || s.is_inflight || s.repacking) continue;
                    if (!s.touched) {
                        // never used: no memory to win back, but it must not grow the process either
                        if (in_service[p] > 1 && VirtualFree(s.base_aligned, pools[p].slot_bytes, MEM_DECOMMIT)) {
                            s.parked = true; ++parked_slots; --in_service[p];
                        }
                        continue;
                    }
                    if (s.locked) continue;
                    const uint64_t age = tick - s.last_tick;
                    const int64_t score = !s.occupied ? INT64_MIN :
                        (static_cast<int64_t>(s.freq) << 24) - static_cast<int64_t>(std::min<uint64_t>(age, 1ULL << 23));
                    cold.push_back({score, (int32_t)i});
                }
            }
            std::sort(cold.begin(), cold.end(), [](const Cold & a, const Cold & b) {
                return a.score != b.score ? a.score < b.score : a.slot < b.slot;
            });
            const double reclaim_floor = 256.0 * 1024.0 * 1024.0;
            const double target_used_pct = hard_cap_pressure ? (cap_pct - 2.5) : (cap_pct - 3.5);
            double need = std::max({reclaim_floor, (used_pct - target_used_pct) * pct_bytes,
                (reserve - avail_mb) * 1024.0 * 1024.0});
            size_t given = 0;
            for (const auto & c : cold) {
                if (need <= 0.0) break;
                auto & s = slots[c.slot];
                auto & pool = pools[s.pool_id];
                if (in_service[s.pool_id] <= 1) continue;
                if (s.occupied) {
                    ++total_evictions;
                    auto dit = tid_to_desc.find(s.key.tensor_id);
                    if (dit != tid_to_desc.end()) ++dit->second->evictions;
                    invalidate_slot(c.slot, false);
                }
                if (!VirtualFree(s.base_aligned, pool.slot_bytes, MEM_DECOMMIT)) continue;
                s.parked = true;
                s.touched = false;
                s.is_repacked = 0;
                ++parked_slots; ++ram_trims; ++given;
                --in_service[s.pool_id];
                need -= (double)pool.slot_bytes;
            }
            for (auto & pool : pools) {
                pool.free_slots.erase(std::remove_if(pool.free_slots.begin(), pool.free_slots.end(),
                    [&](int32_t i) { return slots[i].parked; }), pool.free_slots.end());
            }
            if (given > 0) {
                ++elastic_yields;
                if (proactive_pressure && !hard_cap_pressure) last_proactive_yield = now;
                if (used_pct >= cap_pct - 0.8) {
                    std::fprintf(stderr, "slabllm-engine: RAM cap guard used=%.1f%% cap=%.1f%%, gave back %zu slots (%d parked)\n",
                        used_pct, cap_pct, given, parked_slots);
                } else if (proactive_pressure) {
                    std::fprintf(stderr, "slabllm-engine: proactive RAM cushion used=%.1f%% trigger=%.1f%% cap=%.1f%%, gave back %zu slots (%d parked)\n",
                        used_pct, cap_pct - 2.0, cap_pct, given, parked_slots);
                } else if (paging_pressure) {
                    std::fprintf(stderr, "slabllm-engine: paging pressure pages_output=%.1f/s used=%.1f%% cap=%.1f%%, gave back %zu slots (%d parked)\n",
                        sample.pages_output, used_pct, cap_pct, given, parked_slots);
                } else {
                    std::fprintf(stderr, "slabllm-engine: available RAM below reserve used=%.1f%% cap=%.1f%% avail=%.0f MiB reserve=%ld MiB, gave back %zu slots (%d parked)\n",
                        used_pct, cap_pct, avail_mb, reserve, given, parked_slots);
                }
            }
        } else if (parked_slots > 0 && sample.valid && used_pct <= cap_pct - 4.5 &&
                avail_mb >= reserve + 2048 && sample.modified < 512 && sample.pages_output < 200) {
            double room = std::min(((cap_pct - 4.0) - used_pct) * pct_bytes, (avail_mb - reserve - 2048) * 1024.0 * 1024.0);
            for (auto & pool : pools) {
                for (size_t i = pool.slot_begin; i < pool.slot_end && room > 0.0 && parked_slots > 0; ++i) {
                    auto & s = slots[i];
                    if (!s.parked) continue;
                    if (!VirtualAlloc(s.base_aligned, pool.slot_bytes, MEM_COMMIT, PAGE_READWRITE)) return;
                    s.parked = false;
                    --parked_slots;
                    pool.free_slots.push_back((int32_t)i);
                    room -= (double)pool.slot_bytes;
                }
            }
        }
#endif
    }

    bool ensure_arena_for_stride(size_t max_expert_stride) {
        // Each slot needs aligned(expert_stride + 2 * SLAB_ALIGN) so any 4KB-aligned disk read fits cleanly
        const size_t needed_slot = align_up(max_expert_stride + 2 * SLAB_ALIGN, SLAB_ALIGN);
        if (arena && stride_to_pool.find(needed_slot) != stride_to_pool.end()) {
            return true;
        }
        free_arena();

        // Compute effective budget in MiB
        int32_t budget_mb = configured_budget_mb;
        double tot_mb = 0.0, used_mb = 0.0, cap_mb = 0.0;
        long reserve_mb = 1024;
        const bool auto_budget = budget_mb < 0;
        const double headroom = ram_headroom_mb(tot_mb, used_mb, cap_mb, reserve_mb);
        if (headroom < 0.0) {
            std::fprintf(stderr, "slabllm-engine: cannot query RAM to size the arena\n");
            if (auto_budget) {
                budget_mb = (int32_t)std::max<size_t>(1,
                    (min_arena_bytes() + (1024 * 1024 - 1)) / (1024 * 1024));
            }
        } else if (auto_budget) {
            budget_mb = (int32_t)std::min(headroom, tot_mb * 0.72);
        } else if ((double)budget_mb > headroom) {
            std::fprintf(stderr, "slabllm-engine: requested %d MiB would exceed the %d%% RAM cap, using %.0f MiB\n",
                budget_mb, max_sys_ram_pct, headroom);
            budget_mb = (int32_t)headroom;
        }
#if defined(_WIN32)
        if (headroom <= 0.0 && budget_mb > 0) {
            const size_t min_mb = std::max<size_t>(1, (min_arena_bytes() + (1024 * 1024 - 1)) / (1024 * 1024));
            std::fprintf(stderr, "slabllm-engine: RAM headroom exhausted; allocating minimal fallback arena %zu MiB\n",
                min_mb);
            budget_mb = (int32_t)std::min<size_t>((size_t)std::max(budget_mb, 1), min_mb);
        }
#endif
        effective_budget_mb = budget_mb;

        size_t target_bytes = (size_t)budget_mb * 1024ULL * 1024ULL;

        // v3.1 Size-Class Slab Pools: group registered tensors by exact aligned slot size (zero cross-stride padding waste)
        std::vector<std::pair<size_t, size_t>> class_exp; // (slot_bytes, total_experts_in_class)
        for (const auto * d : tensor_order) {
            const size_t sb = align_up(d->expert_stride + 2 * SLAB_ALIGN, SLAB_ALIGN);
            bool found = false;
            for (auto & kv : class_exp) {
                if (kv.first == sb) { kv.second += (size_t)d->n_experts; found = true; break; }
            }
            if (!found) class_exp.push_back({sb, (size_t)d->n_experts});
        }
        bool has_needed = false;
        for (const auto & kv : class_exp) {
            if (kv.first == needed_slot) { has_needed = true; break; }
        }
        if (!has_needed) class_exp.push_back({needed_slot, 16});

        size_t full_bytes = 0;
        size_t max_sb = needed_slot;
        for (const auto & kv : class_exp) {
            full_bytes += kv.first * kv.second;
            if (kv.first > max_sb) max_sb = kv.first;
        }

        std::vector<size_t> class_slots(class_exp.size(), 0);
        size_t total_slots_cnt = 0;
        size_t total_arena_bytes = 0;
        // Share the bytes between the size classes. False if even the smallest working arena does not fit.
        auto plan_slots = [&](size_t bytes) {
            size_t min_slots = 16, floor_bytes = 0;
            for (const auto & kv : class_exp) floor_bytes += kv.first * min_slots;
            if (floor_bytes > bytes) {
                min_slots = MIN_SLOTS_PER_CLASS;
                floor_bytes = 0;
                for (const auto & kv : class_exp) floor_bytes += kv.first * min_slots;
                if (floor_bytes > bytes) return false;
            }
            total_slots_cnt = 0;
            total_arena_bytes = 0;
            for (size_t i = 0; i < class_exp.size(); ++i) {
                const double share = (double)(class_exp[i].first * class_exp[i].second) / (double)std::max<size_t>(1, full_bytes);
                const size_t most = std::max(min_slots, class_exp[i].second);
                class_slots[i] = full_bytes <= bytes ? most :
                    std::min(most, std::max(min_slots, (size_t)(share * (double)bytes) / class_exp[i].first));
                total_arena_bytes += class_slots[i] * class_exp[i].first;
            }
            // raising the small classes to the minimum can overshoot: take it back from the biggest one
            while (total_arena_bytes > bytes) {
                size_t big = class_exp.size();
                for (size_t i = 0; i < class_exp.size(); ++i) {
                    if (class_slots[i] > min_slots && (big == class_exp.size() ||
                            class_slots[i] * class_exp[i].first > class_slots[big] * class_exp[big].first)) big = i;
                }
                if (big == class_exp.size()) return false;
                --class_slots[big];
                total_arena_bytes -= class_exp[big].first;
            }
            for (size_t n : class_slots) total_slots_cnt += n;
            return true;
        };
        if (!plan_slots(target_bytes)) {
            std::fprintf(stderr, "slabllm-engine: FATAL %zu MiB allowed by the %d%% RAM cap, the smallest arena needs %.0f MiB. "
                "Close other programs or raise --max-sys-ram-pct\n", target_bytes >> 20, max_sys_ram_pct,
                min_arena_bytes() / (1024.0 * 1024.0));
            return false;
        }
        slot_bytes_aligned = max_sb;
        arena_bytes = total_arena_bytes;

#if defined(_WIN32)
        arena = (uint8_t *)VirtualAlloc(nullptr, arena_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        for (int pct = 75; !arena && pct >= 25; pct -= 25) {
            // not enough commit left: a smaller arena still beats the minimal one
            if (!plan_slots(target_bytes / 100 * (size_t)pct)) break;
            arena_bytes = total_arena_bytes;
            arena = (uint8_t *)VirtualAlloc(nullptr, arena_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            std::fprintf(stderr, "slabllm-engine: arena allocation failed, retry at %d%%: %s\n", pct, arena ? "ok" : "failed");
        }
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            inflight[i].evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        }
        if (!sync_evt) {
            sync_evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        }
#if SLAB_HAS_IORING_SDK
        // v2.5: auto IO router — OVERLAPPED wins on small random blocks (<512 KiB e.g. Qwen4 IQ2_M),
        // IoRing wins on larger expert blocks (>=512 KiB e.g. MiniCPM5 848 KiB). Override via SLABLLM_IO.
        if (const char * env_io = std::getenv("SLABLLM_IO")) {
            if (std::strcmp(env_io, "ioring") == 0) io_mode_override = 2;
            else if (std::strcmp(env_io, "overlapped") == 0) io_mode_override = 1;
            else io_mode_override = 0;
        }
        // v2.6 fix: default to OVERLAPPED until IoRing adds RegisterFileHandles + RegisterBuffers
        // (raw IoRing measured 46.3-95.5 MB/s on MiniCPM5). Override via SLABLLM_IO=ioring.
        bool want_ioring = (io_mode_override == 2);
        use_ioring_for_arena = want_ioring && init_ioring();
#endif
        locked_bytes = 0;
#else
        if (posix_memalign((void **)&arena, SLAB_ALIGN, arena_bytes) != 0) {
            arena = nullptr;
        }
#endif
        if (!arena) {
            // Fallback to the smallest working arena if every larger allocation failed
            total_slots_cnt = 0;
            total_arena_bytes = 0;
            for (size_t i = 0; i < class_exp.size(); ++i) {
                class_slots[i] = MIN_SLOTS_PER_CLASS;
                total_slots_cnt += class_slots[i];
                total_arena_bytes += class_slots[i] * class_exp[i].first;
            }
            arena_bytes = total_arena_bytes;
#if defined(_WIN32)
            arena = (uint8_t *)VirtualAlloc(nullptr, arena_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
            if (posix_memalign((void **)&arena, SLAB_ALIGN, arena_bytes) != 0) {
                arena = nullptr;
            }
#endif
        }
        if (!arena) {
            std::fprintf(stderr, "slabllm-engine: FATAL failed to allocate slab arena (%zu bytes)\n", arena_bytes);
            arena_bytes = 0;
            slot_bytes_aligned = 0;
            slots.clear();
            return false;
        }

        slots.resize(total_slots_cnt);
        pools.clear();
        stride_to_pool.clear();
        size_t cur_slot = 0;
        size_t cur_byte_off = 0;
        for (size_t ci = 0; ci < class_exp.size(); ++ci) {
            SizeClassPool pool{};
            pool.slot_bytes = class_exp[ci].first;
            pool.slot_begin = cur_slot;
            const bool rotate = slab_rotate_enabled() && class_slots[ci] >= 2;
            pool.slot_end   = cur_slot + class_slots[ci] - (rotate ? 1 : 0);
            stride_to_pool[pool.slot_bytes] = (uint32_t)pools.size();
            pools.push_back(pool);
            for (size_t k = 0; k < class_slots[ci]; ++k) {
                auto & s = slots[cur_slot++];
                s.occupied = false;
                s.pool_id = (uint32_t)ci;
                if (cur_slot - 1 < pools[ci].slot_end) pools[ci].free_slots.push_back((int32_t)(cur_slot - 1));
                s.base_aligned = arena + cur_byte_off;
                s.data_pad = 0;
                s.last_tick = 0;
                s.freq = 0;
                cur_byte_off += pool.slot_bytes;
            }
            if (rotate) pools[ci].spare = slots[cur_slot - 1].base_aligned;
        }

        if (repack_scratch) {
#if defined(_WIN32)
            VirtualFree(repack_scratch, 0, MEM_RELEASE);
#else
            std::free(repack_scratch);
#endif
            repack_scratch = nullptr;
            repack_scratch_bytes = 0;
        }
        if (max_sb > 0 && !slab_rotate_enabled()) {
#if defined(_WIN32)
            repack_scratch = (uint8_t *)VirtualAlloc(nullptr, max_sb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
            if (posix_memalign((void **)&repack_scratch, SLAB_ALIGN, max_sb) != 0) repack_scratch = nullptr;
#endif
            if (repack_scratch) repack_scratch_bytes = max_sb;
        }

        if (auto_budget) {
            std::fprintf(stderr,
                "slabllm-engine: auto budget pct=%d reserve_mb=%ld cap_mb=%.1f used_mb=%.1f budget_mb=%d arena_mb=%.1f\n",
                max_sys_ram_pct, reserve_mb, cap_mb, used_mb, budget_mb, arena_bytes / (1024.0 * 1024.0));
        }
        std::fprintf(stderr,
            "slabllm-engine: v3.4 initialized Size-Class NVMe Slab Arena: %.1f MiB (%zu slots across %zu size classes) for %.1f MiB virtual MoE experts (cap=%d%% PC RAM) | IO=%s | VirtualLock=%.0f MiB | repack=%s\n",
            arena_bytes / (1024.0 * 1024.0), total_slots_cnt, pools.size(),
            total_virtual_bytes / (1024.0 * 1024.0), max_sys_ram_pct,
#if defined(_WIN32) && SLAB_HAS_IORING_SDK
            use_ioring_for_arena ? "IoRing" : "OVERLAPPED",
            locked_bytes / (1024.0 * 1024.0),
#else
            "OVERLAPPED", 0.0,
#endif
            no_repack ? "OFF" : slab_rotate_enabled() ? "ROTATE" : repack_scratch ? "ON" : "OFF"
        );
        return true;
    }

    bool is_slot_inflight(int32_t sidx) const {
        // v3.5-step1: O(1) flag lookup
        return sidx >= 0 && (size_t)sidx < slots.size() && slots[sidx].is_inflight != 0;
    }

    int32_t find_inflight_by_key(const ExpertKey & k) const {
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (inflight[i].active && inflight[i].key == k) return i;
        }
        return -1;
    }

    bool complete_inflight(int idx, bool record_io_sample = true) {
        auto & pf = inflight[idx];
        if (!pf.active) return !pf.failed;
        const auto _prof_t0 = std::chrono::steady_clock::now();
        auto _prof_acc = [&]() {
            prof_io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _prof_t0).count();
            if (pf.cache_slot >= 0 && (size_t)pf.cache_slot < slots.size()) slots[pf.cache_slot].is_inflight = 0;  // v3.5-step1
        };
#if defined(_WIN32)
#if SLAB_HAS_IORING_SDK
        if (inflight_is_ioring[idx] && ioring_ready) {
            while (pf.active) {
                reap_ioring_completions(true);
                if (std::chrono::steady_clock::now() - _prof_t0 >= std::chrono::seconds(30) && pf.active) {
                    std::fprintf(stderr, "slabllm-engine: ERROR IoRing completion timeout\n");
                    prof_io_wait_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _prof_t0).count();
                    return false; // Keep the slot inflight until the kernel releases it.
                }
            }
            _prof_acc();
            return !pf.failed;
        }
#endif
        DWORD transferred = 0;
        bool ok = false;
        const bool already_done = pf.evt && HasOverlappedIoCompleted(&pf.ov);
        if (pf.evt && pf.file_handle != INVALID_HANDLE_VALUE) {
            DWORD wr = WaitForSingleObject(pf.evt, 30000);
            if (wr == WAIT_OBJECT_0) {
                BOOL gor = GetOverlappedResult(pf.file_handle, &pf.ov, &transferred, FALSE);
                ok = (gor != 0) && ((size_t)transferred >= pf.min_bytes) && !slab_inject_io_fail();
            } else {
                CancelIoEx(pf.file_handle, &pf.ov);
                GetOverlappedResult(pf.file_handle, &pf.ov, &transferred, TRUE);
                std::fprintf(stderr, "slabllm-engine: ERROR async NVMe read timeout/wait failed (wr=%lu)\n", (unsigned long)wr);
                ok = false;
            }
        }
        pf.active = false;
        // Only record true NVMe latency (skip stale delayed-reap samples inflated by CPU compute).
        if (record_io_sample && !already_done) {
            g_slab_io.record(pf.qpc_start, pf.req_bytes);
        }
        io_end();
        if (!ok) {
            std::fprintf(stderr, "slabllm-engine: ERROR async NVMe read failed (got=%lu min=%zu err=%lu)\n",
                (unsigned long)transferred, pf.min_bytes, (unsigned long)GetLastError());
            invalidate_slot(pf.cache_slot);
            pf.failed = true;
            _prof_acc();
            return false;
        }
        pf.failed = false;
#else
        pf.active = false;
#endif
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf.t_start).count();
        nvme_read_bytes += pf.req_bytes;
        nvme_read_ms += ms;
        auto dit = tid_to_desc.find(pf.key.tensor_id);
        if (dit != tid_to_desc.end()) {
            dit->second->bytes_read += pf.req_bytes;
            dit->second->io_wait_ms += ms;
        }
        _prof_acc();
        return true;
    }

    // Finalize the reads the kernel already completed. Never blocks.
    void reap_finished() {
#if defined(_WIN32)
#if SLAB_HAS_IORING_SDK
        if (ioring_ready) reap_ioring_completions(false);
#endif
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (!inflight[i].active) continue;
#if SLAB_HAS_IORING_SDK
            if (inflight_is_ioring[i]) continue;
#endif
            if (HasOverlappedIoCompleted(&inflight[i].ov)) complete_inflight(i, false);
        }
#endif
    }

    void drain_all_inflight() {
        for (int i = 0; i < SLAB_MAX_INFLIGHT; ++i) {
            if (inflight[i].active) complete_inflight(i);
        }
    }

    // Eviction tiers. 0: protect the current expert, the pending ones and the sibling projections still to run.
    // 1: drop the siblings. 2: only the current expert, so that a tiny pool still makes progress.
    bool is_pinned(const CacheSlot & slot, int level) const {
        const int e = slot.key.expert_idx;
        if (!slot.occupied || e < 0) return false;
        if (slot.key.tensor_id == last_pin_tid) {
            return e == last_pin_current || (level <= 1 && e < (int)last_pin_counts.size() && last_pin_counts[e] > 0);
        }
        return level == 0 && last_pin_group && e < (int)group_pin_counts.size() && group_pin_counts[e] > 0 &&
            (last_pin_group->bit(slot.key.tensor_id) & ~last_pin_group->done) != 0;
    }

    int64_t apply_gate_mass_score(const CacheSlot & slot, int64_t score) {
        if (!slot.occupied) return score;
        const double mass = decayed_gate_mass(slot);
        const double bonus_d = std::min(mass * 1048576.0, (double)(INT64_MAX / 4));
        const int64_t bonus = (int64_t)bonus_d;
        score = score > INT64_MAX - bonus ? INT64_MAX : score + bonus;
        auto it = tid_to_desc.find(slot.key.tensor_id);
        if (it != tid_to_desc.end() && it->second->layer_index >= 0 && layer_count > 0 &&
                (uint32_t)it->second->layer_index >= (uint32_t)std::ceil(0.70 * layer_count)) {
            ++late_layer_protections;
            if (score > 0) score += score / 2;
        }
        return score;
    }

    int32_t pick_victim_slot(uint32_t pool_id, int level = 0, bool prefill = false) {
        const auto _prof_t0 = std::chrono::steady_clock::now();
        auto _prof_acc = [&]() {
            prof_victim_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _prof_t0).count();
        };
        auto & pool = pools[pool_id < pools.size() ? pool_id : 0u];
        while (!pool.free_slots.empty()) {
            const int32_t idx = pool.free_slots.back();
            pool.free_slots.pop_back();
            if (!slots[idx].occupied && !is_slot_inflight(idx)) {
                _prof_acc();
                return idx;
            }
        }
        // Optional per-pool clock accounts for hits between evictions.
        static const bool decay_fix = [] {
            const char * v = std::getenv("SLABLLM_DECAY_FIX");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (decay_fix ? tick - pool.last_decay >= 8192ULL : (tick & 8191ULL) == 0) {
            if (decay_fix) pool.last_decay = tick;
            for (size_t i = pool.slot_begin; i < pool.slot_end; ++i) {
                slots[i].freq >>= 1;
            }
        }
        // Evict lowest score (LFU-Decay + LRU recency) among non-inflight, non-active-layer slots in this pool
        static const bool scan_resist = [] {
            const char * v = std::getenv("SLABLLM_SCAN_RESIST");
            return v && std::strcmp(v, "1") == 0;
        }();
        int32_t best_idx = -1;
        int best_priority = 2;
        int64_t best_score = INT64_MAX;
        for (size_t i = pool.slot_begin; i < pool.slot_end; ++i) {
            if (slots[i].parked || is_slot_inflight((int32_t)i) || slots[i].repacking) continue;
            if (is_pinned(slots[i], level)) {
                ++classlru_protections;
                continue;
            }
            uint64_t age = tick - slots[i].last_tick;
            const bool mru = scan_resist && prefill && slots[i].freq == 0;
            int priority = 1;
            int64_t score = 0;
            if (!evict_classlru) {
                priority = 1;
                score = static_cast<int64_t>(slots[i].last_tick); // pure LRU: oldest first
            } else if (mru || slots[i].prefill_insert || slots[i].freq == 0) {
                priority = 0; // prefill / cold class first
                score = -static_cast<int64_t>(std::min<uint64_t>(slots[i].last_tick, INT64_MAX));
            } else {
                priority = 1;
                score = (static_cast<int64_t>(slots[i].freq) << 24) - static_cast<int64_t>(std::min<uint64_t>(age, (1ULL << 23)));
                score = apply_gate_mass_score(slots[i], score);
            }
            if (best_idx < 0 || priority < best_priority || (priority == best_priority && score < best_score)) {
                best_priority = priority;
                best_score = score;
                best_idx = (int32_t)i;
            }
        }
        if (best_idx < 0) {
            _prof_acc();
            return -1;
        }
        if (slots[best_idx].occupied) {
            if (evict_classlru && slots[best_idx].gate_mass > 0.0) ++gate_mass_evictions;
            total_evictions++;
            auto dit = tid_to_desc.find(slots[best_idx].key.tensor_id);
            if (dit != tid_to_desc.end()) {
                dit->second->evictions++;
            }
            invalidate_slot(best_idx, false);
        }
        _prof_acc();
        return best_idx;
    }

    std::vector<int32_t> reserve_victims(uint32_t pid, int limit, bool prefill) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> result;
        if (pid >= pools.size() || limit <= 0) return result;
        auto & pool = pools[pid];
        while (!pool.free_slots.empty() && (int)result.size() < limit) {
            int32_t i = pool.free_slots.back();
            pool.free_slots.pop_back();
            if (!slots[i].occupied && !is_slot_inflight(i)) result.push_back(i);
        }
        if ((int)result.size() < limit) {
            static const bool decay_fix = [] {
                const char * v = std::getenv("SLABLLM_DECAY_FIX");
                return v && std::strcmp(v, "1") == 0;
            }();
            if (decay_fix ? tick - pool.last_decay >= 8192ULL : (tick & 8191ULL) == 0) {
                if (decay_fix) pool.last_decay = tick;
                for (size_t i = pool.slot_begin; i < pool.slot_end; ++i) slots[i].freq >>= 1;
            }
            static const bool scan_resist = [] {
                const char * v = std::getenv("SLABLLM_SCAN_RESIST");
                return v && std::strcmp(v, "1") == 0;
            }();
            using Candidate = std::pair<std::pair<int, int64_t>, int32_t>;
            std::vector<Candidate> heap;
            const size_t need = (size_t)limit - result.size();
            for (size_t i = pool.slot_begin; i < pool.slot_end; ++i) {
                const auto & slot = slots[i];
                if (!slot.occupied || slot.parked || slot.is_inflight || slot.repacking) continue;
                if (is_pinned(slot, 0)) {
                    ++classlru_protections;
                    continue;
                }
                const uint64_t age = tick - slot.last_tick;
                const bool mru = scan_resist && prefill && slot.freq == 0;
                int priority = 1;
                int64_t score = 0;
                if (!evict_classlru) {
                    priority = 1;
                    score = static_cast<int64_t>(slot.last_tick);
                } else if (mru || slot.prefill_insert || slot.freq == 0) {
                    priority = 0; // prefill / cold slots evicted before decode experts
                    score = (mru || prefill)
                        ? -static_cast<int64_t>(std::min<uint64_t>(slot.last_tick, INT64_MAX))
                        : static_cast<int64_t>(slot.last_tick);
                } else {
                    priority = 1;
                    score = (static_cast<int64_t>(slot.freq) << 24) - static_cast<int64_t>(std::min<uint64_t>(age, 1ULL << 23));
                    score = apply_gate_mass_score(slot, score);
                }
                Candidate candidate{{priority, score}, (int32_t)i};
                if (heap.size() < need) {
                    heap.push_back(candidate);
                    std::push_heap(heap.begin(), heap.end());
                } else if (candidate < heap.front()) {
                    std::pop_heap(heap.begin(), heap.end());
                    heap.back() = candidate;
                    std::push_heap(heap.begin(), heap.end());
                }
            }
            std::sort(heap.begin(), heap.end());
            for (const auto & candidate : heap) {
                int32_t i = candidate.second;
                if (evict_classlru && slots[i].gate_mass > 0.0) ++gate_mass_evictions;
                ++total_evictions;
                auto dit = tid_to_desc.find(slots[i].key.tensor_id);
                if (dit != tid_to_desc.end()) ++dit->second->evictions;
                invalidate_slot(i, false);
                result.push_back(i);
            }
        }
        prof_victim_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return result;
    }

    bool submit_direct_read(const SlabTensorDesc & desc, int32_t expert_idx, int32_t sidx, int pf_idx, bool is_prefill = false) {
        if (sidx < 0 || (size_t)sidx >= slots.size()) return false;
        const uint64_t raw_off  = desc.file_offset + (uint64_t)expert_idx * (uint64_t)desc.expert_stride;
        // Handle >4GB offsets cleanly without 32-bit truncation
        const uint64_t al_off64 = raw_off & ~((uint64_t)SLAB_ALIGN - 1ULL);
        const size_t   pad      = (size_t)(raw_off - al_off64);
        const size_t   min_len  = pad + desc.expert_stride;
        const size_t   al_len   = align_up(min_len, SLAB_ALIGN);

        auto & slot = slots[sidx];
        slot.occupied    = true;
        slot.is_repacked = 0;
        slot.lookahead = false;
        slot.fresh = true;
        slot.touched = true;
        slot.is_inflight = 0;              // v3.5-step1: reset; set to 1 if read becomes async-active
        slot.key         = ExpertKey{desc.tensor_id, expert_idx};
        slot.data_pad  = pad;
        slot.last_tick = ++tick;
        slot.gate_mass = is_prefill ? 0.0 : 1.0;
        slot.gate_mass_tick = token_step;
        // v2.2 Tideway: do not pollute LFU hot-set with one-shot prefill experts
        slot.freq      = is_prefill ? 0 : 1;
        slot.prefill_insert = is_prefill;
        if (is_prefill) ++prefill_bypasses;
        key_to_slot[slot.key] = sidx;

        if (slab_inject_io_fail()) {
            std::fprintf(stderr, "slabllm-engine: ERROR injected NVMe read failure (SLABLLM_INJECT_IO_FAIL=1)\n");
            invalidate_slot(sidx);
            return false;
        }

        auto t0 = std::chrono::steady_clock::now();
#if defined(_WIN32)
        if (pf_idx >= 0) {
            auto & pf = inflight[pf_idx];
            if (pf.active) complete_inflight(pf_idx);
            pf.key           = slot.key;
            pf.cache_slot    = sidx;
            pf.req_bytes     = al_len;
            pf.min_bytes     = min_len;
            pf.file_handle   = desc.file->next_handle();
            pf.failed        = false;
            pf.t_start       = t0;
            pf.qpc_start     = g_slab_io.stamp();
#if SLAB_HAS_IORING_SDK
            if (use_ioring_for_arena && ioring_ready) {
                HRESULT hr = p_BuildIoRingReadFile(
                    ioring,
                    IoRingHandleRefFromHandle(pf.file_handle),
                    IoRingBufferRefFromPointer(slot.base_aligned),
                    (UINT32)al_len,
                    al_off64,
                    (UINT_PTR)pf_idx,
                    IOSQE_FLAGS_NONE);
                if (SUCCEEDED(hr)) {
                    pf.active = true;
                    slot.is_inflight = 1;      // v3.5-step1
                    io_begin();
                    inflight_is_ioring[pf_idx] = true;
                    ioring_queued++;
                    ioring_pending_submit = true;
                    return true;
                }
            }
            inflight_is_ioring[pf_idx] = false;
#endif
            ResetEvent(pf.evt);
            std::memset(&pf.ov, 0, sizeof(OVERLAPPED));
            pf.ov.Offset     = (DWORD)(al_off64 & 0xFFFFFFFFULL);
            pf.ov.OffsetHigh = (DWORD)(al_off64 >> 32);
            pf.ov.hEvent     = pf.evt;

            DWORD got = 0;
            io_begin();
            BOOL ok = ReadFile(pf.file_handle, slot.base_aligned, (DWORD)al_len, &got, &pf.ov);
            if (ok) {
                io_end();
                if ((size_t)got < min_len) {
                    std::fprintf(stderr, "slabllm-engine: ERROR short async ReadFile (got=%lu min=%zu)\n", (unsigned long)got, min_len);
                    invalidate_slot(sidx);
                    pf.active = false;
                    pf.failed = true;
                    return false;
                }
                g_slab_io.record(pf.qpc_start, al_len);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                nvme_read_bytes += al_len;
                nvme_read_ms += ms;
                auto dit = tid_to_desc.find(desc.tensor_id);
                if (dit != tid_to_desc.end()) {
                    dit->second->bytes_read += al_len;
                    dit->second->io_wait_ms += ms;
                }
                pf.active = false;
                return true;
            } else if (GetLastError() == ERROR_IO_PENDING) {
                pf.active = true;
                slot.is_inflight = 1;      // v3.5-step1
                return true;
            } else {
                io_end();
                std::fprintf(stderr, "slabllm-engine: ERROR async ReadFile submit failed (err=%lu)\n", (unsigned long)GetLastError());
                invalidate_slot(sidx);
                pf.active = false;
                pf.failed = true;
                return false;
            }
        } else {
            // v2.3: reuse persistent sync_evt handle (zero per-miss kernel handle alloc/free)
            if (!sync_evt) sync_evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ResetEvent(sync_evt);
            OVERLAPPED ov{};
            ov.Offset     = (DWORD)(al_off64 & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(al_off64 >> 32);
            ov.hEvent     = sync_evt;
            DWORD got = 0;
            io_begin();
            HANDLE file_handle = desc.file->next_handle();
            BOOL ok = ReadFile(file_handle, slot.base_aligned, (DWORD)al_len, &got, &ov);
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    DWORD wr = WaitForSingleObject(sync_evt, 30000);
                    if (wr == WAIT_OBJECT_0) {
                        ok = GetOverlappedResult(file_handle, &ov, &got, FALSE);
                    } else {
                        CancelIoEx(file_handle, &ov);
                        GetOverlappedResult(file_handle, &ov, &got, TRUE);
                        std::fprintf(stderr, "slabllm-engine: ERROR sync NVMe read timeout (wr=%lu)\n", (unsigned long)wr);
                        ok = FALSE;
                    }
                } else {
                    std::fprintf(stderr, "slabllm-engine: ERROR sync ReadFile failed (err=%lu)\n", (unsigned long)err);
                }
            }
            io_end();
            if (!ok || (size_t)got < min_len) {
                std::fprintf(stderr, "slabllm-engine: ERROR sync NVMe read incomplete/failed (ok=%d got=%lu min=%zu)\n",
                    (int)ok, (unsigned long)got, min_len);
                invalidate_slot(sidx);
                return false;
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            nvme_read_bytes += al_len;
            nvme_read_ms += ms;
            auto dit = tid_to_desc.find(desc.tensor_id);
            if (dit != tid_to_desc.end()) {
                dit->second->bytes_read += al_len;
                dit->second->io_wait_ms += ms;
            }
            return true;
        }
#else
        (void)pf_idx;
        io_begin();
        ssize_t r = ::pread(desc.file->fd, slot.base_aligned, al_len, (off_t)al_off64);
        io_end();
        if (r < (ssize_t)min_len) {
            std::fprintf(stderr, "slabllm-engine: ERROR pread failed/short (r=%zd min=%zu)\n", r, min_len);
            invalidate_slot(sidx);
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        nvme_read_bytes += al_len;
        nvme_read_ms += ms;
        auto dit = tid_to_desc.find(desc.tensor_id);
        if (dit != tid_to_desc.end()) {
            dit->second->bytes_read += al_len;
            dit->second->io_wait_ms += ms;
        }
        return true;
#endif
    }
};

static SlabEngineState g_slab;

} // namespace

extern "C" {

void ggml_slab_set_auto_info(const char * arch, bool auto_mode, bool lazy_ple, bool mtp_detected, bool mtp_enabled) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.detected_arch = arch ? arch : "";
    g_slab.auto_mode = auto_mode;
    g_slab.lazy_ple_enabled = lazy_ple;
    g_slab.mtp_detected = mtp_detected;
    g_slab.mtp_enabled = mtp_enabled;
}

void ggml_slab_configure(int32_t ram_budget_mb, int32_t max_sys_ram_pct) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.configured_budget_mb = ram_budget_mb;
    g_slab.max_sys_ram_pct = (max_sys_ram_pct >= 20 && max_sys_ram_pct <= 98) ? max_sys_ram_pct : 75;
    g_slab.large_mmap_tensor = false;
    g_slab.enabled = (ram_budget_mb != 0);
}

void ggml_slab_set_large_mmap_tensor(bool present) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.large_mmap_tensor = present;
}

void ggml_slab_set_warm_profile(const char * path) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.warm_profile_path = path ? path : "";
}

void ggml_slab_set_evict_mode(const char * mode) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.evict_classlru = !mode || std::strcmp(mode, "lru") != 0;
}

void ggml_slab_flush_telemetry(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    if (!g_slab.enabled || g_slab.nvme_read_bytes == 0) return;
    double pages = 0.0, modified = 0.0;
    int valid = 0;
#if defined(_WIN32)
    const auto sample = g_slab.memory_sampler.read();
    pages = sample.pages_input;
    modified = sample.modified;
    valid = (int)sample.valid;
#endif
    double pages_output = 0.0;
#if defined(_WIN32)
    pages_output = sample.pages_output;
#endif
    g_slab.emit_v50_line(pages, pages_output, modified, valid);
}

void ggml_slab_save_warm_profile(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    const std::string path = g_slab.resolve_warm_path();
    if (path.empty() || g_slab.slots.empty()) return;
    struct Hot { uint32_t freq; uint64_t tick; double gate_mass; std::string name; int32_t expert; };
    std::vector<Hot> hot;
    for (const auto & slot : g_slab.slots) {
        if (!slot.occupied || slot.freq == 0 || slot.prefill_insert) continue;
        auto it = g_slab.tid_to_desc.find(slot.key.tensor_id);
        if (it == g_slab.tid_to_desc.end()) continue;
        hot.push_back({slot.freq, slot.last_tick, g_slab.decayed_gate_mass(slot), it->second->name, slot.key.expert_idx});
    }
    std::sort(hot.begin(), hot.end(), [](const Hot & a, const Hot & b) {
        return a.gate_mass != b.gate_mass ? a.gate_mass > b.gate_mass :
            (a.freq != b.freq ? a.freq > b.freq : a.tick > b.tick);
    });
    if (hot.size() > 256) hot.resize(256);
    std::ofstream out(path, std::ios::trunc);
    if (!out) return;
    out << "SLAB_WARM_V50\n";
    for (const auto & h : hot) out << h.name << ' ' << h.expert << ' ' << h.freq << ' ' << h.gate_mass << '\n';
    std::fprintf(stderr, "[SLAB_V50] warm_profile saved path=%s entries=%zu\n", path.c_str(), hot.size());
}

void ggml_slab_load_warm_profile(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    if (!g_slab.enabled || g_slab.warm_loaded) return;
    const std::string path = g_slab.resolve_warm_path();
    if (path.empty()) return;
    std::ifstream in(path);
    if (!in) return;
    std::string line;
    if (!std::getline(in, line) || (line != "SLAB_WARM_V42" && line != "SLAB_WARM_V50")) return;
    int loaded = 0;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string name;
        int expert = -1;
        uint32_t freq = 0;
        double gate_mass = 0.0;
        if (!(ss >> name >> expert >> freq) || expert < 0) continue;
        ss >> gate_mass; // v4.2 warm profiles have no gate-mass field.
        for (auto * desc : g_slab.tensor_order) {
            if (desc->name != name || expert >= desc->n_experts) continue;
            if (!g_slab.ensure_arena_for_stride(desc->expert_stride)) break;
            const ExpertKey key{desc->tensor_id, expert};
            if (g_slab.key_to_slot.find(key) != g_slab.key_to_slot.end()) break;
            const int32_t sidx = g_slab.pick_victim_slot(g_slab.pool_for_stride(desc->expert_stride));
            if (sidx < 0) break;
            if (g_slab.submit_direct_read(*desc, expert, sidx, -1, false)) {
                g_slab.slots[sidx].fresh = false;
                g_slab.slots[sidx].freq = std::max(1u, freq);
                g_slab.slots[sidx].gate_mass = std::max(0.0, gate_mass);
                g_slab.slots[sidx].gate_mass_tick = g_slab.token_step;
                ++loaded;
            }
            break;
        }
        if (loaded >= 64) break;
    }
    g_slab.warm_loaded = true;
    std::fprintf(stderr, "[SLAB_V50] warm_profile loaded path=%s entries=%d\n", path.c_str(), loaded);
}

bool ggml_slab_idle_release(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    if (!g_slab.enabled || !g_slab.arena || g_slab.idle_released) return false;
    g_slab.drain_all_inflight();
    if (g_slab.nvme_read_bytes > 0) {
        double pages = 0.0, modified = 0.0;
        double pages_output = 0.0;
        int valid = 0;
#if defined(_WIN32)
        const auto sample = g_slab.memory_sampler.read();
        pages = sample.pages_input;
        pages_output = sample.pages_output;
        modified = sample.modified;
        valid = (int)sample.valid;
#endif
        g_slab.emit_v50_line(pages, pages_output, modified, valid);
    }
    g_slab.free_arena();
    g_slab.idle_released = true;
    std::fprintf(stderr, "[SLAB_V50] idle-sleep released expert arena\n");
    return true;
}

bool ggml_slab_idle_wake(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    if (!g_slab.enabled || !g_slab.idle_released) return false;
    if (g_slab.tensor_order.empty()) return false;
    const bool ok = g_slab.ensure_arena_for_stride(g_slab.tensor_order.front()->expert_stride);
    if (ok) {
        g_slab.idle_released = false;
        std::fprintf(stderr, "[SLAB_V50] idle-sleep wake reallocated expert arena\n");
    }
    return ok;
}

bool ggml_slab_is_enabled(void) {
    return g_slab.enabled;
}

void ggml_slab_reset(void) {
    ggml_slab_save_warm_profile();
    ggml_slab_flush_telemetry();
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.reset();
}

void ggml_slab_set_no_repack(bool no_repack) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.no_repack = no_repack;
}

bool ggml_slab_preflight(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    if (!g_slab.enabled || g_slab.tensor_order.empty()) return true;
    double tot_mb = 0.0, used_mb = 0.0, cap_mb = 0.0;
    long reserve_mb = 0;
    const double headroom = g_slab.ram_headroom_mb(tot_mb, used_mb, cap_mb, reserve_mb);
    const double need = g_slab.min_arena_bytes() / (1024.0 * 1024.0);
    if (headroom < 0.0 || headroom >= need) return true;
    std::fprintf(stderr, "slabllm-engine: refusing to start, RAM used %.0f MiB, cap %.0f MiB (%d%%), reserve %ld MiB: "
        "%.0f MiB left and the smallest arena needs %.0f MiB\n",
        used_mb, cap_mb, g_slab.max_sys_ram_pct, reserve_mb, headroom, need);
    return false;
}

bool ggml_slab_no_repack(void) {
    return g_slab.no_repack;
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
    desc->name          = ggml_get_name(tensor) ? ggml_get_name(tensor) : "";
    if (desc->name.compare(0, 4, "blk.") == 0) {
        char * end = nullptr;
        const unsigned long layer = std::strtoul(desc->name.c_str() + 4, &end, 10);
        if (end != desc->name.c_str() + 4 && *end == '.' && layer < INT32_MAX) {
            desc->layer_index = (int32_t)layer;
            g_slab.layer_count = std::max(g_slab.layer_count, (uint32_t)layer + 1);
        }
    }
    if (g_slab.model_path_hint.empty()) g_slab.model_path_hint = spath;
    desc->file          = df;
    desc->file_offset   = file_offset;
    desc->expert_stride = expert_stride_bytes;
    desc->n_experts     = n_experts;
    desc->active_ptr    = nullptr;

    {
        const std::string name = ggml_get_name(tensor);
        const size_t dot = name.find('.', 4);
        if (name.compare(0, 4, "blk.") == 0 && dot != std::string::npos && dot > 4 &&
                name.find_first_not_of("0123456789", 4) == dot) {
            const std::string suffix = name.substr(dot + 1);
            if (suffix == "ffn_up_exps.weight" || suffix == "ffn_gate_exps.weight" ||
                    suffix == "ffn_down_exps.weight" || suffix == "ffn_gate_up_exps.weight") {
                auto & group = g_slab.projection_groups[name.substr(0, dot)];
                const unsigned long layer = std::strtoul(name.c_str() + 4, nullptr, 10);
                if (layer < UINT32_MAX) {
                    desc->layer_index = (int32_t)layer;
                    g_slab.layer_count = std::max(g_slab.layer_count, (uint32_t)layer + 1);
                    auto next = g_slab.projection_groups.find("blk." + std::to_string(layer + 1));
                    if (next != g_slab.projection_groups.end()) group.next = &next->second;
                    if (layer > 0) {
                        auto prev = g_slab.projection_groups.find("blk." + std::to_string(layer - 1));
                        if (prev != g_slab.projection_groups.end()) prev->second.next = &group;
                    }
                }
                uint32_t * id = suffix == "ffn_up_exps.weight" ? &group.up :
                    suffix == "ffn_gate_exps.weight" ? &group.gate :
                    suffix == "ffn_down_exps.weight" ? &group.down : &group.fused;
                if (*id == UINT32_MAX) {
                    *id = desc->tensor_id;
                    desc->group = &group;
                }
            }
        }
    }

    g_slab.total_virtual_bytes += (uint64_t)expert_stride_bytes * (uint64_t)n_experts;
    SlabTensorDesc * raw_desc = desc.get();
    g_slab.tid_to_desc[raw_desc->tensor_id] = raw_desc;
    g_slab.tensor_order.push_back(raw_desc);
    g_slab.tensors[tensor] = std::move(desc);
    return true;
}

void ggml_slab_prefetch_active(
        const struct ggml_tensor * tensor,
        const int64_t * matrix_row_counts,
        int32_t n_experts) {
    if (!tensor || !matrix_row_counts) return;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return;
    auto & desc = *it->second;

    if (!g_slab.ensure_arena_for_stride(desc.expert_stride)) return;

    // v2.2 Tideway: detect prefill / speculative batch-verify phase vs single-token decode
    int32_t active_exp = 0;
    int64_t total_rows = 0;
    for (int32_t e = 0; e < n_experts; ++e) {
        if (matrix_row_counts[e] > 0) {
            active_exp++;
            total_rows += matrix_row_counts[e];
        }
    }
    const bool is_prefill = (active_exp > 0) && (total_rows > (int64_t)active_exp * 2);
#if defined(_WIN32)
    const int max_pf = std::min(is_prefill ? SLAB_MAX_INFLIGHT : 16, g_slab_io.qd());
#else
    const int max_pf = is_prefill ? SLAB_MAX_INFLIGHT : 16;
#endif

    // v2.3: snapshot active experts for current layer so sync misses never evict them
    g_slab.last_pin_group = nullptr;
    g_slab.last_pin_current = -1;
    g_slab.last_pin_tid = desc.tensor_id;
    g_slab.last_pin_counts.assign(matrix_row_counts, matrix_row_counts + n_experts);

    int pf_slot = 0;
    for (int32_t e = 0; e < n_experts; ++e) {
        if (matrix_row_counts[e] <= 0) continue;
        if (pf_slot >= max_pf || g_slab.io_room() <= 0) break;
        ExpertKey key{desc.tensor_id, e};
        if (g_slab.key_to_slot.find(key) != g_slab.key_to_slot.end()) {
            continue; // Already resident in RAM cache!
        }
        int32_t sidx = g_slab.pick_victim_slot(g_slab.pool_for_stride(desc.expert_stride));
        if (sidx < 0) break;
        g_slab.submit_direct_read(desc, e, sidx, pf_slot++, is_prefill);
    }

#if defined(_WIN32) && SLAB_HAS_IORING_SDK
    // v2.4/v2.5: submit ALL queued IoRing reads for this layer + lookahead in 1 kernel syscall!
    g_slab.flush_ioring_submit();
#endif
}

const void * ggml_slab_acquire_expert_ex(
        const struct ggml_tensor * tensor,
        int32_t expert_idx,
        bool * out_is_repacked) {
    if (out_is_repacked) *out_is_repacked = false;
    std::unique_lock<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return nullptr;
    auto & desc = *it->second;

    if (!g_slab.ensure_arena_for_stride(desc.expert_stride)) {
        if (!g_slab.ensure_arena_for_stride(desc.expert_stride)) {
            desc.active_ptr = nullptr;
            return nullptr;
        }
    }
    g_slab.idle_released = false;

    ExpertKey key{desc.tensor_id, expert_idx};

    // If an async OVERLAPPED prefetch is in flight for this expert, wait for it without holding g_slab.mtx
    int pf_idx = g_slab.find_inflight_by_key(key);
#if defined(_WIN32)
    bool waited_unlocked = false;
    LONGLONG waited_qpc = 0;
    uint64_t waited_bytes = 0;
    if (pf_idx >= 0) {
        const bool is_ring =
#if SLAB_HAS_IORING_SDK
            g_slab.inflight_is_ioring[pf_idx];
#else
            false;
#endif
        if (!is_ring && g_slab.inflight[pf_idx].evt && !HasOverlappedIoCompleted(&g_slab.inflight[pf_idx].ov)) {
            HANDLE wait_evt = g_slab.inflight[pf_idx].evt;
            waited_qpc = g_slab.inflight[pf_idx].qpc_start;
            waited_bytes = g_slab.inflight[pf_idx].req_bytes;
            const auto wt0 = std::chrono::steady_clock::now();
            lk.unlock();
            WaitForSingleObject(wait_evt, 30000);
            lk.lock();
            g_slab.prof_io_wait_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wt0).count();
            waited_unlocked = true;
            pf_idx = g_slab.find_inflight_by_key(key);
        }
    }
#endif
    if (pf_idx >= 0) {
#if defined(_WIN32)
        if (waited_unlocked) g_slab_io.record(waited_qpc, waited_bytes);
        bool ok = g_slab.complete_inflight(pf_idx, !waited_unlocked);
#else
        bool ok = g_slab.complete_inflight(pf_idx);
#endif
        g_slab.prefetch_hits++;
        g_slab.cache_misses++;
        desc.prefetch_hits++;
        desc.misses++;
        if (!ok) {
            desc.active_ptr = nullptr;
            return nullptr;
        }
        auto sit = g_slab.key_to_slot.find(key);
        if (sit != g_slab.key_to_slot.end()) {
            auto & slot = g_slab.slots[sit->second];
            slot.fresh = false;
            g_slab.note_lookahead_hit(slot);
            if (out_is_repacked) *out_is_repacked = (slot.is_repacked != 0);
            desc.active_ptr = slot.base_aligned + slot.data_pad;
            return desc.active_ptr;
        }
    }

    // Check RAM cache hit
    auto sit = g_slab.key_to_slot.find(key);
    if (sit != g_slab.key_to_slot.end()) {
        auto & slot = g_slab.slots[sit->second];
        g_slab.note_lookahead_hit(slot);
        slot.last_tick = ++g_slab.tick;
        if (slot.freq < 65535) slot.freq++;
        g_slab.count_use(desc, slot);
        if (out_is_repacked) *out_is_repacked = (slot.is_repacked != 0);
        desc.active_ptr = slot.base_aligned + slot.data_pad;
        return desc.active_ptr;
    }

    // Cache miss not prefetched: synchronous Direct-I/O read into victim slot (v2.3: protect active layer)
    g_slab.cache_misses++;
    desc.misses++;
    const uint32_t pool_id = g_slab.pool_for_stride(desc.expert_stride);
    int32_t sidx = -1;
    for (int level = 0; level <= 2 && sidx < 0; ++level) sidx = g_slab.pick_victim_slot(pool_id, level);
    if (sidx < 0) {
        // A full queue can temporarily own every available slot. Complete a read before retrying.
        for (int j = 0; j < SLAB_MAX_INFLIGHT && sidx < 0; ++j) {
            if (!g_slab.inflight[j].active) continue;
            g_slab.complete_inflight(j);
            sidx = g_slab.pick_victim_slot(pool_id, 2);
        }
    }
    if (sidx < 0 || !g_slab.submit_direct_read(desc, expert_idx, sidx, -1)) {
        desc.active_ptr = nullptr;
        return nullptr;
    }
    auto & slot = g_slab.slots[sidx];
    slot.fresh = false;
    if (out_is_repacked) *out_is_repacked = (slot.is_repacked != 0);
    desc.active_ptr = slot.base_aligned + slot.data_pad;
    return desc.active_ptr;
}

const void * ggml_slab_acquire_expert(
        const struct ggml_tensor * tensor,
        int32_t expert_idx) {
    return ggml_slab_acquire_expert_ex(tensor, expert_idx, nullptr);
}

bool ggml_slab_repack_active_slot(
        const struct ggml_tensor * tensor,
        int32_t expert_idx,
        ggml_slab_repack_cb cb) {
    const auto _prof_t0 = std::chrono::steady_clock::now();
    auto _prof_acc = [&]() {
        g_slab.prof_repack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _prof_t0).count();
    };
    if (!tensor || !cb || g_slab.no_repack) return false;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return false;
    auto & desc = *it->second;

    ExpertKey key{desc.tensor_id, expert_idx};
    auto sit = g_slab.key_to_slot.find(key);
    if (sit == g_slab.key_to_slot.end()) return false;
    auto & slot = g_slab.slots[sit->second];
    if (slot.is_repacked) return true;
    if (slot.repacking || slot.is_inflight) return false;

    uint8_t * slot_ptr = slot.base_aligned + slot.data_pad;
    if (slab_rotate_enabled()) {
        auto & pool = g_slab.pools[slot.pool_id];
        if (!pool.spare || pool.spare_busy) return false;
        if (cb(tensor, slot_ptr, pool.spare + slot.data_pad, desc.expert_stride) != 0) return false;
        std::swap(slot.base_aligned, pool.spare);
        slot.is_repacked = 1;
        desc.has_repacked = true;
        desc.active_ptr = slot.base_aligned + slot.data_pad;
        _prof_acc();
        return true;
    }
    if (!g_slab.repack_scratch || g_slab.repack_scratch_bytes < desc.expert_stride) return false;
    std::memcpy(g_slab.repack_scratch, slot_ptr, desc.expert_stride);
    if (cb(tensor, g_slab.repack_scratch, slot_ptr, desc.expert_stride) == 0) {
        slot.is_repacked = 1;
        desc.has_repacked = true;
        _prof_acc();
        return true;
    }
    // Restore raw bytes on unexpected partial write / unsupported shape
    std::memcpy(slot_ptr, g_slab.repack_scratch, desc.expert_stride);
    slot.is_repacked = 0;
    _prof_acc();
    return false;
}

int32_t ggml_slab_prepare_layer_v39(
        const struct ggml_tensor * tensor, const int64_t * matrix_row_counts,
        int32_t n_experts, const void ** out_hit_ptrs, uint8_t * out_hit_repacked, bool is_prefill, bool want_repacked) {
    if (!tensor || !matrix_row_counts || !out_hit_ptrs || n_experts <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    struct PrepareTimer {
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~PrepareTimer() {
            g_slab.prof_prepare_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    } prepare_timer;
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return 0;
    auto & desc = *it->second;

    if (!g_slab.ensure_arena_for_stride(desc.expert_stride)) {
        for (int32_t e = 0; e < n_experts; ++e) {
            out_hit_ptrs[e] = nullptr;
            if (out_hit_repacked) out_hit_repacked[e] = 0;
        }
        return n_experts;
    }

    int32_t active_exp = 0;
    int64_t total_rows = 0;
    for (int32_t e = 0; e < n_experts; ++e) {
        if (matrix_row_counts[e] > 0) {
            active_exp++;
            total_rows += matrix_row_counts[e];
        }
    }
    // Some MoE graphs put n_expert_used in ne[2], so the caller prefill flag stays true on decode.
    if (is_prefill && active_exp > 0 && total_rows <= (int64_t)active_exp * 2) {
        is_prefill = false;
    }
#if defined(_WIN32)
    const int max_pf = std::min(is_prefill ? SLAB_MAX_INFLIGHT : 16, g_slab_io.qd());
#else
    const int max_pf = is_prefill ? SLAB_MAX_INFLIGHT : 16;
#endif

    // The legacy path pins only the current tensor.
    g_slab.last_pin_group = nullptr;
    // Keep all routed siblings pinned until the next layer is prepared.
    ProjectionGroup * group = desc.group;
    const bool first_projection = group && group != g_slab.last_prepared_group &&
        desc.tensor_id != group->down;
    g_slab.last_prepared_group = group;
    if (group) {
        if (first_projection) group->prepared = 0;
        group->done = group->prepared; // a projection is finished once the next one is prepared
        group->prepared |= group->bit(desc.tensor_id);
    }
    // The siblings are pinned only when every pool can hold the routed experts several times over.
    bool group_fits = group && group->complete() && active_exp > 0 && desc.n_experts == n_experts;
    if (group_fits) {
        const uint32_t ids[] = {group->up, group->gate, group->fused, group->down};
        for (uint32_t id : ids) {
            if (id == UINT32_MAX) continue;
            auto d = g_slab.tid_to_desc.find(id);
            if (d == g_slab.tid_to_desc.end() || d->second->n_experts != n_experts) {
                group_fits = false;
                break;
            }
            const uint32_t pool_id = g_slab.pool_for_stride(d->second->expert_stride);
            const auto & pool = g_slab.pools[pool_id];
            if (pool.slot_end - pool.slot_begin < (size_t)active_exp * 4) {
                group_fits = false;
                break;
            }
        }
    }
    const bool xpf_ready = slab_xpf_enabled() && group_fits;
    // Abandoned reads (wrong lookahead, siblings of another layer) held their queue entry until XPF ran.
    g_slab.reap_finished();
    if (first_projection || !group) {
        if (!is_prefill) {
            if (desc.layer_index >= 0) {
                if (desc.layer_index <= g_slab.last_layer_seen) ++g_slab.token_step;
                g_slab.last_layer_seen = desc.layer_index;
            } else if (!g_slab.tensor_order.empty() && desc.tensor_id == g_slab.tensor_order.front()->tensor_id) {
                ++g_slab.token_step;
            }
        }
        g_slab.follow_ram_cap();
    }
    g_slab.last_pin_group = group_fits ? group : nullptr;
    g_slab.last_pin_tid = desc.tensor_id;
    g_slab.last_pin_current = -1;
    g_slab.last_pin_counts.assign(matrix_row_counts, matrix_row_counts + n_experts);
    g_slab.group_pin_counts = g_slab.last_pin_counts;

    std::vector<int32_t> route_order;
    route_order.reserve((size_t)active_exp);
    for (int32_t e = 0; e < n_experts; ++e) {
        if (matrix_row_counts[e] <= 0) continue;
        route_order.push_back(e);
        if (is_prefill && matrix_row_counts[e] > 1) {
            g_slab.wave_prefill_dedups += (uint64_t)(matrix_row_counts[e] - 1);
        }
    }
    if (is_prefill) {
        std::sort(route_order.begin(), route_order.end(), [&](int32_t a, int32_t b) {
            return desc.file_offset + (uint64_t)a * desc.expert_stride <
                desc.file_offset + (uint64_t)b * desc.expert_stride;
        });
    }

    int pf_submitted = 0;
    int pf_cursor = 0;
    int32_t n_misses = 0;
    int wanted = 0, available = 0;
    for (int32_t e : route_order) {
        const ExpertKey key{desc.tensor_id, e};
        if (g_slab.key_to_slot.find(key) == g_slab.key_to_slot.end()) ++wanted;
    }
    // Non-blocking drain: only wait on stale cross-layer reads if queue has no room for current layer's misses
    auto count_avail = [&]() {
        int free_cnt = 0;
        for (int j = 0; j < SLAB_MAX_INFLIGHT; ++j) if (!g_slab.inflight[j].active) ++free_cnt;
        return std::min(free_cnt, g_slab.io_room());
    };
    available = count_avail();
    if (first_projection && available < std::min(wanted, max_pf)) {
        g_slab.reap_finished();
        available = count_avail();
        for (int j = 0; j < SLAB_MAX_INFLIGHT && available < std::min(wanted, max_pf); ++j) {
            if (g_slab.inflight[j].active && !group->contains(g_slab.inflight[j].key.tensor_id)) {
                g_slab.complete_inflight(j);
                available = count_avail();
            }
        }
    }
    auto victims = g_slab.reserve_victims(g_slab.pool_for_stride(desc.expert_stride),
        std::min(wanted, std::min(max_pf, available)), is_prefill);
    size_t victim_cursor = 0;

    for (int32_t e = 0; e < n_experts; ++e) {
        out_hit_ptrs[e] = nullptr;
        if (out_hit_repacked) out_hit_repacked[e] = 0;
    }
    for (int32_t e : route_order) {

        ExpertKey key{desc.tensor_id, e};
        auto sit = g_slab.key_to_slot.find(key);
        const bool resident = sit != g_slab.key_to_slot.end() && !g_slab.slots[sit->second].is_inflight;
        if (resident && want_repacked && !g_slab.slots[sit->second].is_repacked) {
            // A read finished outside acquire (lookahead, full queue, cleanup) left raw bytes here. The miss
            // pass repacks it before use: computing it raw would change the float order against stock.
            ++n_misses;
            ++g_slab.raw_deferred;
        } else if (resident) {
            auto & slot = g_slab.slots[sit->second];
            g_slab.note_lookahead_hit(slot);
            slot.last_tick = ++g_slab.tick;
            if (!is_prefill) {
                if (slot.freq < 65535) slot.freq++;
                slot.prefill_insert = false;
                g_slab.note_route(slot, (double)matrix_row_counts[e]);
            }
            g_slab.count_use(desc, slot);
            out_hit_ptrs[e] = slot.base_aligned + slot.data_pad;
            if (out_hit_repacked) out_hit_repacked[e] = slot.is_repacked;
        } else {
            n_misses++;
            if (sit == g_slab.key_to_slot.end() && g_slab.find_inflight_by_key(key) < 0 && pf_submitted < max_pf) {
                // v3.4: pick a free inflight slot so QD=K batch never stalls on an active read
                int chosen_pf = -1;
                for (int k = 0; k < SLAB_MAX_INFLIGHT; ++k) {
                    int cand = (pf_cursor + k) % SLAB_MAX_INFLIGHT;
                    if (!g_slab.inflight[cand].active) {
                        chosen_pf = cand;
                        pf_cursor = (cand + 1) % SLAB_MAX_INFLIGHT;
                        break;
                    }
                }
                if (chosen_pf >= 0) {
                    if (victim_cursor < victims.size()) {
                        const int32_t sidx = victims[victim_cursor++];
                        if (g_slab.submit_direct_read(desc, e, sidx, chosen_pf, is_prefill)) {
                            if (!is_prefill) {
                                g_slab.note_route(g_slab.slots[sidx], (double)matrix_row_counts[e]);
                            }
                            pf_submitted++;
                        }
                    }
                }
            }
        }
    }

    while (victim_cursor < victims.size()) {
        const int32_t i = victims[victim_cursor++];
        g_slab.pools[g_slab.slots[i].pool_id].free_slots.push_back(i);
    }

    // Submit 100%-certain current-layer sibling misses (XPF) on decode BEFORE speculative N+1 lookahead.
    // Skip XPF during prefill so up's large sequential wave owns the full NVMe queue without stalling.
    if (xpf_ready && first_projection && !is_prefill) {
        const uint32_t siblings[] = {group->up, group->gate, group->fused, group->down};
        for (uint32_t id : siblings) {
            if (id == UINT32_MAX || id == desc.tensor_id) continue;
            auto & sibling = *g_slab.tid_to_desc.at(id);
            for (int e = 0; e < n_experts; ++e) {
                if (matrix_row_counts[e] <= 0) continue;
                const ExpertKey key{id, e};
                if (g_slab.key_to_slot.find(key) != g_slab.key_to_slot.end() ||
                        g_slab.find_inflight_by_key(key) >= 0) continue;
                int pf = -1;
                for (int j = 0; j < SLAB_MAX_INFLIGHT; ++j) {
                    if (!g_slab.inflight[j].active) { pf = j; break; }
                }
                if (pf < 0 || g_slab.io_room() <= 0) break;
                const int32_t slot = g_slab.pick_victim_slot(g_slab.pool_for_stride(sibling.expert_stride), 0, is_prefill);
                if (slot < 0) break;
                if (g_slab.submit_direct_read(sibling, e, slot, pf, is_prefill)) {
                    ++g_slab.xpf_submitted;
                }
            }
        }
    }

    // N+1 Markov transition lookahead (confidence-gated, uses remaining queue headroom after XPF).
    static const bool lookahead = [] {
        const char * v = std::getenv("SLABLLM_LOOKAHEAD");
        return !v || std::strcmp(v, "0") != 0;
    }();
    static const int lookahead_k = [] {
        const char * v = std::getenv("SLABLLM_LOOKAHEAD_K");
        if (!v) return SLAB_MAX_INFLIGHT;
        char * end = nullptr;
        const long k = std::strtol(v, &end, 10);
        return end != v && *end == '\0' && k >= 1 && k <= SLAB_MAX_INFLIGHT ? (int)k : SLAB_MAX_INFLIGHT;
    }();
    if (lookahead && first_projection && group) {
        if (is_prefill) {
            group->prior_count = 0;
            g_slab.last_route_group = nullptr;
            g_slab.last_route_count = 0;
        } else {
            std::array<int32_t, SLAB_ROUTE_MAX> current{};
            int count = 0;
            for (int e = 0; e < n_experts && count < SLAB_ROUTE_MAX; ++e)
                if (matrix_row_counts[e] > 0) current[count++] = e;
            auto * previous = g_slab.last_route_group;
            if (previous && previous->next == group) {
                for (int i = 0; i < g_slab.last_route_count; ++i) {
                    previous->note_transition_from(g_slab.last_route_experts[i], n_experts);
                    for (int j = 0; j < count; ++j)
                        previous->observe(g_slab.last_route_experts[i], current[j], n_experts);
                }
            }
            g_slab.last_route_group = group;
            g_slab.last_route_count = count;
            g_slab.last_route_experts = current;
            if (group->route_freq.size() != (size_t)n_experts) {
                group->route_freq.assign(n_experts, 0);
                group->route_tick.assign(n_experts, 0);
            }
            group->prior_route = current;
            group->prior_count = count;
            const uint64_t route_time = ++g_slab.tick;
            for (int i = 0; i < count; ++i) {
                const int e = current[i];
                if (group->route_freq[e] < UINT32_MAX) ++group->route_freq[e];
                group->route_tick[e] = route_time;
            }
            auto * next = group->next;
            if (next && next->complete() &&
                    group->transitions.size() == (size_t)n_experts &&
                    group->transition_obs.size() == (size_t)n_experts) {
                const uint32_t target = next->fused != UINT32_MAX ? next->fused : next->up;
                auto d = g_slab.tid_to_desc.find(target);
                if (d != g_slab.tid_to_desc.end() && d->second->n_experts == n_experts) {
                    auto & dest = *d->second;
                    int route_limit = lookahead_k;
#if defined(_WIN32)
                    const int tier = g_slab_io.tier.load(std::memory_order_relaxed);
                    route_limit = std::min(route_limit, tier == 0 ? 4 : tier == 1 ? 2 : 0);
#else
                    route_limit = std::min(route_limit, 4);
#endif
                    uint32_t min_votes = 3;
                    double min_max_p_prior = 0.45;
                    double min_avg_p_prior = 0.30;
                    double min_max_p_cold = 0.60;
                    bool require_prior = false;
                    if (g_slab.lookahead_submitted >= 32) {
                        const double prec = (double)g_slab.lookahead_hits / (double)g_slab.lookahead_submitted;
                        if (prec < 0.25 && g_slab.lookahead_submitted >= 48) {
                            route_limit = 0; // Precision circuit-breaker: stop wasting NVMe bandwidth
                        } else if (prec < 0.40) {
                            min_votes = 5;
                            min_max_p_prior = 0.65;
                            min_avg_p_prior = 0.45;
                            require_prior = true;
                            route_limit = std::min(route_limit, 1);
                        }
                    }
                    if (route_limit > 0) {
                        struct MarkovCand {
                            int32_t expert;
                            uint32_t votes;
                            double max_p;
                            double score;
                        };
                        std::array<MarkovCand, SLAB_ROUTE_MAX * SLAB_TRANSITIONS> cands{};
                        int n_cands = 0;
                        uint32_t total_obs = 0;
                        for (int i = 0; i < count; ++i) {
                            const int from = current[i];
                            const uint32_t obs = group->transition_obs[from];
                            if (obs < 4) continue;
                            total_obs += obs;
                            for (const auto & entry : group->transitions[from]) {
                                if (entry.expert < 0 || entry.expert >= n_experts || entry.count == 0) continue;
                                const double p = std::min(1.0, (double)entry.count / (double)obs);
                                int found = -1;
                                for (int k = 0; k < n_cands; ++k) {
                                    if (cands[k].expert == entry.expert) { found = k; break; }
                                }
                                if (found >= 0) {
                                    cands[found].votes += entry.count;
                                    if (p > cands[found].max_p) cands[found].max_p = p;
                                } else if (n_cands < (int)cands.size()) {
                                    cands[n_cands++] = {entry.expert, entry.count, p, 0.0};
                                }
                            }
                        }
                        if (total_obs > 0 && n_cands > 0) {
                            int kept = 0;
                            for (int k = 0; k < n_cands; ++k) {
                                const double avg_p = std::min(1.0, (double)cands[k].votes / (double)total_obs);
                                bool in_prior = false;
                                for (int p = 0; p < next->prior_count; ++p) {
                                    if (next->prior_route[p] == cands[k].expert) { in_prior = true; break; }
                                }
                                if (require_prior && !in_prior) continue;
                                const bool pass = in_prior
                                    ? (cands[k].votes >= min_votes && (cands[k].max_p >= min_max_p_prior || avg_p >= min_avg_p_prior))
                                    : (cands[k].votes >= (min_votes + 1) && cands[k].max_p >= min_max_p_cold);
                                if (pass) {
                                    cands[k].score = (in_prior ? 0.25 : 0.0) + 0.55 * cands[k].max_p + 0.30 * avg_p;
                                    cands[kept++] = cands[k];
                                }
                            }
                            std::sort(cands.begin(), cands.begin() + kept, [](const MarkovCand & a, const MarkovCand & b) {
                                return a.score != b.score ? a.score > b.score : a.votes > b.votes;
                            });
                            int submitted = 0;
                            g_slab.reap_finished();
                            for (int i = 0; i < kept && submitted < route_limit; ++i) {
                                const int e = cands[i].expert;
                                const ExpertKey key{target, e};
                                if (g_slab.key_to_slot.find(key) != g_slab.key_to_slot.end() ||
                                        g_slab.find_inflight_by_key(key) >= 0) continue;
                                int pf = -1;
                                for (int j = 0; j < SLAB_MAX_INFLIGHT; ++j)
                                    if (!g_slab.inflight[j].active) { pf = j; break; }
                                if (pf < 0 || g_slab.io_room() <= 2) break;
                                const int32_t slot = g_slab.pick_victim_slot(g_slab.pool_for_stride(dest.expert_stride));
                                if (slot < 0) break;
                                if (g_slab.submit_direct_read(dest, e, slot, pf)) {
                                    g_slab.slots[slot].lookahead = true;
                                    ++g_slab.lookahead_submitted;
                                    ++submitted;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#if defined(_WIN32) && SLAB_HAS_IORING_SDK
    g_slab.flush_ioring_submit();
#endif
    return n_misses;
}

// The hits of the tensor are computed: keep only the experts still to come (and the pinned siblings).
void ggml_slab_begin_misses(const struct ggml_tensor * tensor, const int32_t * pending, int32_t n_pending, int32_t n_experts) {
    if (!tensor || !pending || n_experts <= 0) return;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return;
    g_slab.last_pin_tid = it->second->tensor_id;
    g_slab.last_pin_current = -1;
    g_slab.last_pin_counts.assign(n_experts, 0);
    for (int k = 0; k < n_pending; ++k) {
        if (pending[k] >= 0 && pending[k] < n_experts) g_slab.last_pin_counts[pending[k]] = 1;
    }
}

void ggml_slab_release_layer_hits(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.last_pin_group = nullptr;
    g_slab.last_pin_current = -1;
    g_slab.last_pin_tid = UINT32_MAX;
    g_slab.last_pin_counts.clear();
}

void ggml_slab_refill_layer(const struct ggml_tensor * tensor, int32_t current,
        const int32_t * pending, int32_t n_pending, int32_t n_experts, bool prefill) {
    if (!tensor || !pending || current < 0 || current >= n_experts) return;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return;
    auto & desc = *it->second;
    g_slab.reap_finished();
    g_slab.last_pin_tid = desc.tensor_id;
    g_slab.last_pin_current = current;
    for (int k = 0; k < n_pending && g_slab.io_room() > 0; ++k) {
        const int e = pending[k];
        if (e < 0 || e >= desc.n_experts || e == current) continue;
        const ExpertKey key{desc.tensor_id, e};
        if (g_slab.key_to_slot.find(key) != g_slab.key_to_slot.end()) continue;
        int pf = -1;
        for (int j = 0; j < SLAB_MAX_INFLIGHT; ++j) if (!g_slab.inflight[j].active) { pf = j; break; }
        if (pf < 0) break;
        const int32_t slot = g_slab.pick_victim_slot(g_slab.pool_for_stride(desc.expert_stride), 0, prefill);
        if (slot < 0) break;
        g_slab.submit_direct_read(desc, e, slot, pf, prefill);
    }
#if defined(_WIN32) && SLAB_HAS_IORING_SDK
    g_slab.flush_ioring_submit();
#endif
}

int32_t ggml_slab_prepare_layer_v38(const struct ggml_tensor * tensor,
        const int64_t * counts, int32_t n, const void ** ptrs, uint8_t * repacked, bool is_prefill) {
    return ggml_slab_prepare_layer_v39(tensor, counts, n, ptrs, repacked, is_prefill, false);
}

int32_t ggml_slab_prepare_layer_v34(const struct ggml_tensor * tensor,
        const int64_t * counts, int32_t n, const void ** ptrs, uint8_t * repacked) {
    int active = 0; int64_t rows = 0;
    if (counts) for (int i = 0; i < n; ++i) if (counts[i] > 0) { ++active; rows += counts[i]; }
    return ggml_slab_prepare_layer_v38(tensor, counts, n, ptrs, repacked, active > 0 && rows > active * 2LL);
}

int32_t ggml_slab_prepare_layer(
        const struct ggml_tensor * tensor,
        const int64_t * matrix_row_counts,
        int32_t n_experts,
        const void ** out_hit_ptrs) {
    return ggml_slab_prepare_layer_v34(tensor, matrix_row_counts, n_experts, out_hit_ptrs, nullptr);
}

bool ggml_slab_is_cached_ready(
        const struct ggml_tensor * tensor,
        int32_t expert_idx) {
    if (!tensor || expert_idx < 0) return false;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return false;
    ExpertKey key{it->second->tensor_id, expert_idx};
    if (g_slab.key_to_slot.find(key) == g_slab.key_to_slot.end()) return false;
    return g_slab.find_inflight_by_key(key) < 0;
}

const void * ggml_slab_get_active_ptr(const struct ggml_tensor * tensor) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return nullptr;
    return it->second->active_ptr;
}

ggml_slab_stats ggml_slab_get_stats(void) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    ggml_slab_stats st{};
    st.enabled            = g_slab.enabled;
    std::snprintf(st.detected_arch, sizeof(st.detected_arch), "%s", g_slab.detected_arch.c_str());
    st.ram_cap_pct = g_slab.max_sys_ram_pct;
    for (const auto & file : g_slab.open_files) st.io_handles += (int32_t) file.second->handle_count();
#if defined(_WIN32) && SLAB_HAS_IORING_SDK
    st.ioring_depth = g_slab.ioring_ready ? g_slab.ioring_depth : 0;
#endif
    st.auto_mode = g_slab.auto_mode;
    st.xpf_enabled = slab_xpf_enabled();
    const char * lookahead = std::getenv("SLABLLM_LOOKAHEAD");
    st.lookahead_enabled = !lookahead || std::strcmp(lookahead, "0") != 0;
    st.lazy_ple_enabled = g_slab.lazy_ple_enabled;
    st.mtp_detected = g_slab.mtp_detected;
    st.mtp_enabled = g_slab.mtp_enabled;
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
    st.nvme_read_ms       = g_slab.nvme_busy_ms > 0.0 ? g_slab.nvme_busy_ms : g_slab.nvme_read_ms;
    st.total_evictions    = g_slab.total_evictions;
    st.slot_bytes_aligned = g_slab.slot_bytes_aligned;
    int32_t sum_exp = 0;
    for (const auto * d : g_slab.tensor_order) {
        sum_exp += d->n_experts;
    }
    st.total_experts      = sum_exp;
    st.victim_ms = g_slab.prof_victim_ms;
    st.repack_ms = g_slab.prof_repack_ms;
    st.io_wait_ms = g_slab.prof_io_wait_ms;
    st.xpf_submitted = g_slab.xpf_submitted;
    st.lookahead_submitted = g_slab.lookahead_submitted;
    st.lookahead_hits = g_slab.lookahead_hits;
    st.prepare_ms = g_slab.prof_prepare_ms;
    st.raw_deferred = g_slab.raw_deferred;
    st.ram_trims = g_slab.ram_trims;
    st.parked_slots = g_slab.parked_slots;
    st.prefill_bypasses = g_slab.prefill_bypasses;
    st.classlru_protections = g_slab.classlru_protections;
    st.gate_mass_evictions = g_slab.gate_mass_evictions;
    st.late_layer_protections = g_slab.late_layer_protections;
    st.wave_prefill_dedups = g_slab.wave_prefill_dedups;
#if defined(_WIN32)
    st.pages_output_s = g_slab.memory_sampler.read().pages_output;
#endif
    st.raw_computes = g_slab.raw_computes.load(std::memory_order_relaxed);
    st.raw_kernel_computes = g_slab.raw_kernel_computes.load(std::memory_order_relaxed);
    st.fused_pairs = g_slab.fused_pairs.load(std::memory_order_relaxed);
    st.moe_op_ms = g_slab.prof_moe_op_us.load(std::memory_order_relaxed) / 1000.0;
    return st;
}

int32_t ggml_slab_get_layer_stats(ggml_slab_layer_stats * out, int32_t max_layers) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    const int32_t total = (int32_t)g_slab.tensor_order.size();
    if (!out || max_layers <= 0) return total;
    std::unordered_map<uint32_t, int32_t> res_counts;
    for (const auto & kv : g_slab.key_to_slot) {
        res_counts[kv.first.tensor_id]++;
    }
    const int32_t n = std::min(total, max_layers);
    for (int32_t i = 0; i < n; ++i) {
        const auto * d = g_slab.tensor_order[i];
        out[i].tensor_id           = d->tensor_id;
        out[i].n_experts           = d->n_experts;
        out[i].resident_slots      = res_counts[d->tensor_id];
        out[i].expert_stride_bytes = d->expert_stride;
        out[i].hits                = d->hits;
        out[i].misses              = d->misses;
        out[i].prefetch_hits       = d->prefetch_hits;
        out[i].evictions           = d->evictions;
        out[i].bytes_read          = d->bytes_read;
        out[i].io_wait_ms          = d->io_wait_ms;
    }
    return n;
}

bool ggml_slab_repack_rotate_enabled(void) { return slab_rotate_enabled(); }

void * ggml_slab_repack_begin(const struct ggml_tensor * tensor, int32_t expert) {
    if (!tensor || !slab_rotate_enabled()) return nullptr;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return nullptr;
    auto sit = g_slab.key_to_slot.find(ExpertKey{it->second->tensor_id, expert});
    if (sit == g_slab.key_to_slot.end()) return nullptr;
    auto & slot = g_slab.slots[sit->second];
    auto & pool = g_slab.pools[slot.pool_id];
    if (!pool.spare || pool.spare_busy || slot.is_inflight || slot.is_repacked || slot.repacking) return nullptr;
    pool.spare_busy = true;
    slot.repacking = true;
    return pool.spare + slot.data_pad;
}

const void * ggml_slab_repack_finish(const struct ggml_tensor * tensor, int32_t expert, bool success) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return nullptr;
    auto sit = g_slab.key_to_slot.find(ExpertKey{it->second->tensor_id, expert});
    if (sit == g_slab.key_to_slot.end()) return nullptr;
    auto & slot = g_slab.slots[sit->second];
    auto & pool = g_slab.pools[slot.pool_id];
    if (!slot.repacking || !pool.spare_busy) return nullptr;
    if (success) {
        std::swap(slot.base_aligned, pool.spare);
        slot.is_repacked = 1;
        it->second->has_repacked = true;
    }
    slot.repacking = false;
    pool.spare_busy = false;
    it->second->active_ptr = slot.base_aligned + slot.data_pad;
    return it->second->active_ptr;
}

// A tensor can be used with a different activation layout on a later graph.
void ggml_slab_require_raw(const struct ggml_tensor * tensor) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end() || !it->second->has_repacked) return;
    const uint32_t tid = it->second->tensor_id;
    for (size_t i = 0; i < g_slab.slots.size(); ++i) {
        auto & slot = g_slab.slots[i];
        if (slot.occupied && slot.key.tensor_id == tid && slot.is_repacked && !slot.is_inflight && !slot.repacking) {
            g_slab.invalidate_slot((int32_t)i);
        }
    }
    it->second->has_repacked = false;
}

// SlabLLM v3.5-step2: parallel repack-at-admission helpers
void * ggml_slab_get_repack_scratch(size_t * out_bytes) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    if (out_bytes) *out_bytes = g_slab.repack_scratch_bytes;
    return g_slab.repack_scratch;
}

void ggml_slab_mark_slot_repacked(const struct ggml_tensor * tensor, int32_t expert_idx) {
    if (!tensor) return;
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    auto it = g_slab.tensors.find(tensor);
    if (it == g_slab.tensors.end()) return;
    ExpertKey key{it->second->tensor_id, expert_idx};
    auto sit = g_slab.key_to_slot.find(key);
    if (sit == g_slab.key_to_slot.end()) return;
    g_slab.slots[sit->second].is_repacked = 1;
    it->second->has_repacked = true;
}

void ggml_slab_note_raw_compute(bool exact) {
    (exact ? g_slab.raw_kernel_computes : g_slab.raw_computes).fetch_add(1, std::memory_order_relaxed);
}

void ggml_slab_note_fused_pair(void) {
    g_slab.fused_pairs.fetch_add(1, std::memory_order_relaxed);
}

void ggml_slab_add_moe_op_us(int64_t us) {
    if (us > 0) g_slab.prof_moe_op_us.fetch_add((uint64_t) us, std::memory_order_relaxed);
}

void ggml_slab_add_prof_repack_ms(double ms) {
    std::lock_guard<std::mutex> lk(g_slab.mtx);
    g_slab.prof_repack_ms += ms;
}

// SlabLLM v3.5-step3b: block until the first of expert_ids[] completes (NVMe completion-order scheduling).
// Returns index i (0..n_experts-1) whose read is ready, or 0 as safe fallback. Does NOT consume the slot
// or clear inflight — ggml_slab_acquire_expert_ex remains the sole finalizer.
int ggml_slab_wait_any_expert(const struct ggml_tensor * tensor, const int * expert_ids, int n_experts) {
    if (!tensor || !expert_ids || n_experts <= 1 || !ggml_slab_is_tensor(tensor)) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    int best = 0;
    bool waited = false;
    {
        std::unique_lock<std::mutex> lk(g_slab.mtx);
        auto it = g_slab.tensors.find(tensor);
        if (it == g_slab.tensors.end()) return 0;
        const uint32_t tid = it->second->tensor_id;
#if defined(_WIN32)
        for (;;) {
            if (std::chrono::steady_clock::now() - t0 >= std::chrono::seconds(30)) {
                std::fprintf(stderr, "slabllm-engine: ERROR wait-any timeout, cancelling pending reads\n");
                for (int j = 0; j < SLAB_MAX_INFLIGHT; ++j) {
                    auto & pf = g_slab.inflight[j];
#if SLAB_HAS_IORING_SDK
                    if (g_slab.inflight_is_ioring[j]) continue;
#endif
                    if (pf.active && pf.key.tensor_id == tid && pf.file_handle != INVALID_HANDLE_VALUE)
                        CancelIoEx(pf.file_handle, &pf.ov);
                }
                break;
            }
#if SLAB_HAS_IORING_SDK
            // Reap completions before examining the slot map. IoRing has no OVERLAPPED event.
            if (g_slab.ioring_ready) g_slab.reap_ioring_completions(false);
            bool ring_pending = false;
#endif
            HANDLE handles[MAXIMUM_WAIT_OBJECTS];
            int handle_to_i[MAXIMUM_WAIT_OBJECTS];
            int n_h = 0;
            for (int i = 0; i < n_experts; ++i) {
                const ExpertKey key{tid, (int32_t)expert_ids[i]};
                const auto sit = g_slab.key_to_slot.find(key);
                const int pf = g_slab.find_inflight_by_key(key);
                if (sit != g_slab.key_to_slot.end() && pf < 0) {
                    best = i;
                    goto done_wait;
                }
                if (pf < 0) continue;
#if SLAB_HAS_IORING_SDK
                if (g_slab.inflight_is_ioring[pf]) {
                    ring_pending = true;
                    continue;
                }
#endif
                const auto & pending = g_slab.inflight[pf];
                if (!pending.evt) continue;
                if (HasOverlappedIoCompleted(&pending.ov)) {
                    best = i;
                    goto done_wait;
                }
                bool dup = false;
                for (int j = 0; j < n_h; ++j) if (handles[j] == pending.evt) dup = true;
                if (!dup && n_h < MAXIMUM_WAIT_OBJECTS) {
                    handles[n_h] = pending.evt;
                    handle_to_i[n_h++] = i;
                }
            }
#if SLAB_HAS_IORING_SDK
            if (ring_pending && n_h == 0) {
                waited = true;
                g_slab.reap_ioring_completions(true);
                continue;
            }
#endif
            if (n_h == 0) break; // No submitted read; acquire performs the fallback.
            DWORD timeout = 30000;
#if SLAB_HAS_IORING_SDK
            // A mixed queue must also make progress on IoRing completions.
            if (ring_pending) timeout = 1;
#endif
            waited = true;
            // Release g_slab.mtx around blocking NVMe wait so /slab/stats polling never stalls.
            lk.unlock();
            const DWORD wr = WaitForMultipleObjects((DWORD)n_h, handles, FALSE, timeout);
            lk.lock();
            if (wr >= WAIT_OBJECT_0 && wr < WAIT_OBJECT_0 + (DWORD)n_h) {
                best = handle_to_i[wr - WAIT_OBJECT_0];
                break;
            }
            if (wr == WAIT_TIMEOUT) continue;
            std::fprintf(stderr, "slabllm-engine: ERROR WaitForMultipleObjects failed (err=%lu)\n",
                (unsigned long)GetLastError());
            break;
        }
done_wait:;
#else
        for (int i = 0; i < n_experts; ++i) {
            const ExpertKey key{tid, (int32_t)expert_ids[i]};
            if (g_slab.key_to_slot.find(key) != g_slab.key_to_slot.end() &&
                    g_slab.find_inflight_by_key(key) < 0) {
                best = i;
                break;
            }
        }
#endif
        if (waited) {
            g_slab.prof_io_wait_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
    }
    return best;
}

} // extern "C"
