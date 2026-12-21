# SlabLLM Architecture

## 1. Why Standard `mmap` Fails on 32 GB Windows Laptops
When `llama.cpp` loads a `17–19 GB` GGUF via `mmap` (especially with `REPACK=1`), Windows maps weight pages into the OS Standby Page Cache and working set without a live system-wide ceiling. On a real workstation already running Windows + browser (`~9–12 GB`), total physical RAM spikes to **98%**, triggering pagefile thrashing and UI freezes.

## 2. SlabLLM's 5 Core Engineering Primitives

### A. Cross-Platform Zero-OS-Cache Direct-I/O (`crates/slab-core/src/async_io.rs`)
- **Windows:** `CreateFileW` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + 4 KiB sector-aligned `VirtualAlloc` slab + concurrent `Q=8` `ReadFile` / `WaitForMultipleObjects` async queue.
- **macOS (Apple Silicon):** `fcntl(fd, F_NOCACHE, 1)` + `pread` (bypasses macOS Unified Buffer Cache).
- **Linux:** `O_DIRECT` + `pread` (clean fallback if filesystem rejects `O_DIRECT`).
- **Zero-RAM Embeddings:** `token_embd.weight` (`~700–980 MB` on 30B+ models) is never pinned in RAM; each token fetches its single `4–6 KB` row directly in `< 0.05 ms`, freeing space for **+2 to +3 additional full dense layers** or **+120 MoE expert slots**.

### B. Live System-RAM Admission Guard (`clamp_engine_budget_gb`)
Before allocating weights or slabs, SlabLLM queries live physical memory (`GlobalMemoryStatusEx` / `/proc/meminfo` / `sysctl`) and clamps the engine budget so `used_now + engine_budget <= total_ram * (max_sys_ram_pct / 100.0)` (default **70%**, leaving **30% ≈ 9.4 GB** always free).

### C. Adaptive MoE Expert Cache + Block-Grouped Prefill (`moe_engine.rs`)
- Separates GGUF tensors into **Dense Core** (~5–10% of file, pinned in RAM) and **Routed Experts** (~90–95% of file, addressable in 4 KiB-aligned `FileSlice` units on NVMe).
- **LFU-Decay + Layer-Weighted Eviction:** Tracks per-expert access frequency with exponential decay (`×0.88` every 12 tokens) + early-layer retention bias. Achieved **96.9% real router decode hit rate** on `Qwen3-Coder-30B-A3B` (`32.4 MB/tok` NVMe I/O).
- **Block-Grouped Prefill:** Groups all prompt tokens activating the same `(layer, expert_id)` so each expert is read from NVMe **at most once per layer**, beating `llama.cpp b13559` prefill by **+36%** (`4.40` vs `3.23 tok/s`).

### D. Dense Models > RAM (`dense_engine.rs`)
- Pins layers `0..K` strictly inside the live 70% RAM ceiling and streams cold layers `K..N-1` through a **2-layer Ping-Pong `AlignedSlab`** on a persistent background Direct-I/O thread overlapped with CPU AVX-512 VNNI compute.
- **Lossless Prompt-Lookup Multi-Token Verification (`--speculate-k 4`):** Proposes up to `K` draft tokens from n-gram context history and verifies all `K+1` tokens in **1 single NVMe sweep** via batched VNNI matvec. Reduces NVMe bytes/token by **5.7× to 10×** with **bit-identical greedy output**.

### E. Hardware AVX-512 VNNI + Lock-Free ThreadPool (`quant.rs`)
- Quantizes activations once per matvec to `Q8_K` (`BlockQ8K` with 16-element `bsums`), then runs `_mm512_dpbusd_epi32` (64 `u8 × i8` MACs/cycle) for `Q4_K` and `Q6_K`.
- Persistent Dekker-synchronized spin-hybrid worker pool dispatches cores with zero mutex acquisition while spinning hot.
- Expert-parallel MoE dispatch executes all `top_k` experts with a single thread barrier per layer (24× fewer barriers per token).

## 3. Universal Open-Weight Path (`v1.1` ggml Patch)
To bring this exact Direct-I/O bounded-RAM slab to all 60+ open-weight architectures (`Qwen`, `Meta`, `GPT-OSS`, `Kimi`, `Mistral`, `DeepSeek`, `LFM2`, `GLM`, `Gemma`, `Inkling`, `Nemotron`, `Granite`, `Phi`, `Ernie`, `Laguna`, `MiniMax`) and `MXFP4` without duplicating model graphs, `v1.1` hooks the `SlabAllocator` into `ggml`'s tensor loader and `GGML_OP_MUL_MAT_ID` dispatch.
