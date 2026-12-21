# Changelog — SlabLLM

All notable changes and verified measurements are documented here. Every metric comes from real runs on `Dell Latitude 5420` (`i7-1185G7`, `31.39 GiB` DDR4-3200, Intel Iris Xe, `0 GPU`, Kingston `SNV3S1000G` NVMe).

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
