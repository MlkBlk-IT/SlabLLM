# Changelog — SlabLLM

All notable changes and verified measurements are documented here. Every metric comes from real runs on `Dell Latitude 5420` (`i7-1185G7`, `31.39 GiB` DDR4-3200, Intel Iris Xe, `0 GPU`, Kingston `SNV3S1000G` NVMe).

## `v3.9` — 2026-12-23 (branch `slabllm-v39`, not yet released)

- Build: Clang/LLVM 23.1.7, 14 `ggml-cpu-*.dll`, 0 `libomp140` imports, server SHA-256 `CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5`.
- Raw GGUF kernels with the stock float order (`Q4_K`, `Q2_K`, `Q4_0`, `IQ4_NL`, `MXFP4`), repack `0 ms`, unit test `32,160` comparisons per type with `0` differences.
- Gate + up fusion level 1; slot table hash fix (Qwen4 decode `-5.4 %` / `-0.7 %` against stock, same session).
- Flint `Q4_K_M`: `8.88 tok/s` short, `7.25 tok/s` long, output identical to stock. NemoChonk 95B MXFP4: `3.22` / `3.20 tok/s` under `72.2 %` RAM.
- Known limits: one slow Flint long run out of three (`3.53 tok/s`, disk wait), cold start on short prompts, no stock reference for NemoChonk 95B.

## `v2.0.0` — 2026-12-21 (`SlabLLM Engine v2.0` — Native `ggml-slab` Deep Core Integration)

### What's New
- **New `ggml-slab` subsystem inside `ggml-base` + `ggml-cpu.c` ([`engine-src/ggml-slab.h`](engine-src/ggml-slab.h), [`engine-src/ggml-slab.cpp`](engine-src/ggml-slab.cpp), [`patches/slabllm-v2.0-engine.patch`](patches/slabllm-v2.0-engine.patch))** — ports SlabLLM's NVMe Direct-I/O + bounded-RAM LFU-Decay MoE Expert Cache + async `OVERLAPPED` prefetch directly into `ggml_compute_forward_mul_mat_id` while keeping **100% of `llama.cpp`'s model families, quants, and native AVX-512 VNNI kernels** (MIT license, full upstream credit to `ggml-org/llama.cpp`):
  - `--slab-moe-mb <N>` (`SLABLLM_MOE_MB`): virtualizes 3D MoE `_exps.weight` tensors (`0` bytes RAM allocated upfront!) onto a bounded Direct-I/O NVMe slab arena (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on Windows, `F_NOCACHE` on macOS, `O_DIRECT` on Linux).
  - `--cache-disk-ttl <SEC>` (`LLAMA_ARG_CACHE_DISK_TTL`): automatic 1-hour (configurable) TTL expiry & pruning for persistent NVMe prompt KV-cache.
  - Live HTTP endpoints on `slabllm-server`: `GET /slab/stats` (real-time hits/misses/prefetch/NVMe MB/s/RAM telemetry) and `POST /cache/flush` (deterministic Windows NVMe KV-cache flush).

### Verified Head-to-Head (`Qwen3-Coder-30B-A3B`, `17.28 GiB`, raw JSON: [`benchmarks/slabllm_v2_vs_llamacpp.json`](benchmarks/slabllm_v2_vs_llamacpp.json))
- **Standard `llama.cpp` (`--slab-moe-mb 0`, mmap)**: `30.25 s` load, **`30.86 GB` (`98.3%` PC RAM!)**, `24.54 GB` RSS, `17.64 s` cold / `5.13 s` warm (`10.74–12.77 tok/s`).
- **`SlabLLM Engine v2.0` (`--slab-moe-mb 12288`)**: **`5.23 s` load (`5.8×` faster)**, **`17.37 GB` (`55.3%` PC RAM, `-13.49 GB` saved!)**, **`10.65 GB` RSS (`2.3×` less)**, **`17.47 s` cold (`8.69 tok/s`) / `5.09 s` warm (`10.51 tok/s`)**, `76.3%` hit rate (`199,761` hits + `50,501` async prefetch hits), `POST /cache/flush` = `2` `.cache` files.
- **`SlabLLM Engine v2.0` (`--slab-moe-mb 4096`)**: **`3.45 s` load (`8.8×` faster)**, **`13.03 GB` (`41.5%` PC RAM, `-17.83 GB` saved!)**, **`5.04 GB` RSS (`4.87×` less)**, `1.23–1.71 tok/s` (honest NVMe streaming trade-off at 24% expert residency).

---

## `v1.1.0` — 2026-12-21 (Upstream `ggml` / `llama.cpp` Patch & Community Harness)

### What's New
- **Upstream minimal `llama.cpp` / `ggml` patch ([`patches/slabllm-v1.1-directio-ramcap.patch`](patches/slabllm-v1.1-directio-ramcap.patch), `4 files, 141+/1-` lines)** — brings SlabLLM's zero-OS-cache + live RAM ceiling discipline to **all 60+ `llama.cpp` open-weight model families and quants**:
  - `src/llama-mmap.cpp`: adds real **macOS Apple Silicon `F_NOCACHE`** Direct-I/O (previously `-lm dio` silently fell back to buffered OS page cache on macOS).
  - `common/common.h` & `common/arg.cpp`: adds opt-in `--max-sys-ram-pct <20..98>` and `--max-sys-ram-strict` (`LLAMA_ARG_MAX_SYS_RAM_PCT` / `LLAMA_ARG_MAX_SYS_RAM_STRICT`).
  - `common/common.cpp`: cross-platform live OS RAM query (`GlobalMemoryStatusEx` Windows, `mach host_statistics64` macOS, `/proc/meminfo` Linux), sums all split GGUF shards, auto-switches `load_mode=auto` → `dio` before OS page-cache saturation, and aborts cleanly (`exit 1`, `0.06 s`, zero crash) under `--max-sys-ram-strict`.
- **Zero-dependency community benchmark script** ([`scripts/bench_vs_mmap.py`](scripts/bench_vs_mmap.py)) — 1 command on Windows, macOS, or Linux outputs a shareable Markdown comparison table.
- **Ready-to-post upstream RFC** ([`docs/RFC_LLAMA_CPP_UPSTREAM.md`](docs/RFC_LLAMA_CPP_UPSTREAM.md)) + living engineering log ([`PROGRESS.md`](PROGRESS.md)).
- **Release `v1.1.0` assets** now ship the `.patch` and `bench_vs_mmap.py` alongside the 4-platform `slab-core` binaries and `SHA256SUMS.txt`.

### Verified Measurements (`v1.1.0`)
- **`Qwen3-Coder-30B-A3B` (`17.28 GiB` MoE, `ctx 2048`, `4T`)**:
  - Patched `llama-server --max-sys-ram-pct 85` (`auto → dio`): **`12.16 tok/s` decode** (`13.09 tok/s` multi-ISA `b13560 -lm dio`), **`14.6–15.6 s` load**, **`26.0–26.9 GiB` (`82.9–85.8%`) RAM** — vs **LM Studio CPU (`--gpu off`)** at **`31.19 GiB` (`99.4%` RAM, 200 MB free!)**, `32.26 s` load, `11.66 tok/s`.
  - Strict refusal (`--max-sys-ram-pct 60 --max-sys-ram-strict`): clean exit `1` in **`0.06 s`**.
- **`Muse-Glimmer-1.5-30B` (`14.61 GiB` Dense, `--max-sys-ram-pct 85`)**: **`1.88 tok/s` median** (`1.97` max = **81% of DDR4-3200 physical bandwidth ceiling**), **`4.27 tok/s` prefill**, **`22.02 GiB` (`70.1%`) RAM**.

---

## `v1.0.0` — 2026-12-21 (Initial Open-Source MIT Launch)
- `930 KB` zero-dependency pure-Rust `slab-core` runtime (`Windows AVX-512 VNNI`, `macOS Apple Silicon`, `Linux x64`).
- `54` measured runs across 4 MoE & Dense models (`Qwen3-Coder-30B` `61.3%` PC RAM vs `98%` `mmap`, `0.61 s` load, `96.9%` hit; `SpecK4` lossless dense verification `12/12`).
- Live 2-turn OpenAI + Unified-Memory MCP (`:8767`) tool calling verified at `67.8% / 66.9%` PC RAM.
