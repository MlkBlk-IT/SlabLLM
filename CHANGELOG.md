# Changelog — SlabLLM

All notable changes and verified measurements are documented here. Every metric comes from real runs on `Dell Latitude 5420` (`i7-1185G7`, `31.39 GiB` DDR4-2667 (configured; mixed 2667+3200 DIMMs), Intel Iris Xe, `0 GPU`, Kingston `SNV3S1000G` NVMe).

## `v5.1.0` — 2026-12-25 (publié)

5 pépites dans `engine-src/ggml/src/ggml-slab.cpp` (77 hunks vs v5.0.1), mergées dans `main` (branche `perf-v5.1` supprimée) ; `release/v5.0.1/` **non modifié**. Version strings alignées : `--version` → `SlabLLM Engine v5.1.0` (build `1.2.0-dev`, commit `9a8ab21`), `GET /slab/stats` → `engine_version: "5.1.0"` (plus de `v4.2`/`v4.0`).

Release `release/v5.1.0/` : AVX-512+Vulkan `slabllm-server.exe` SHA-256 `9CA1A8DEE1D8195472C5BB7CB43CB3C1CBD7D4FE3539BA2ADAC38FB40665930C` (+22 DLLs, `ggml-base.dll` `37F6ED1E…B8B3`), AVX2+Vulkan `slabllm-server.exe` SHA-256 `AB7218AD3AB2650563B93CA3635C18E068FE8C612C4E9AFDF74D97D297502D9D` (+8 DLLs) ; ZIPs `SlabLLM-v5.1.0-win-x64-avx512-vulkan.zip` `BE8C64FA…8B07` et `SlabLLM-v5.1.0-win-x64-avx2-vulkan.zip` `5EE31754…FBD9` ; somme globale : `release/v5.1.0/SHA256SUMS.txt`. Smoke-test : `--version` = v5.1.0, `/health` 200, `/slab/stats` `5.1.0`, 0 process résiduel. CUDA non compilé (`nvcc` absent).

- **Pépite 1** `SlabIoWindow::tier` : bascule sur débit effectif (MiB/s sur fenêtre glissante) + latence normalisée par le probe (`set_probe_baseline`, `fast_ms_limit 14–24 ms`, `slow_ms_limit 25–45 ms`, hystérésis) → plus de repli `SLOW (1 handle / QD=2)` sur NVMe réel.
- **Pépite 2** `gate_mass` indexée sur un compteur `token_step` (au lieu du tick global), `note_route` ignoré pendant le prefill, `prefill_insert || freq == 0` filtrés dans `reserve_victims`, `gate_mass_tick` aligné au chargement `.slabwarm`.
- **Pépite 3** lookahead N+1 : table Markov `transitions` réellement consommée (compteur d'observations, seuils de confiance) + disjoncteur de précision (`route_limit = 0` sous 25 % de précision après 48 soumissions) + drain `complete_inflight` non bloquant.
- **Pépite 4** `follow_ram_cap` : cible proactive `cap−3.5`, hard-cap `cap−2.5`, hystérésis d'unpark à `cap−4.5`, `pages_input` retiré du calcul de `need`.
- **Pépite 5** `g_slab.mtx` relâché autour de `WaitForMultipleObjects` (`ggml_slab_wait_any_expert`).

**A/B mesuré** (`-c 8192`, Gemma-4-26B-A4B Q4_K_M, `temp=0 seed=42 n_predict=160`, cap 75, n=1 par côté) — détail et caveats : `BENCHMARK_V5_1_AB.md`, JSON brut `D:\Temp\ab_v51_results.json` :

| Metric | v5.0.1 | v5.1.0 |
|---|---:|---:|
| Prefill PP (t/s) | 15.669 | **20.456** (+30.6 %) |
| Decode TG (t/s) | 3.239 | **3.580** (+10.5 %) |
| Hit rate (%) | 70.611 | **75.896** (+5.29 pts) |
| NVMe BW (MiB/s) | 1 010.6 | **1 116.7** (+10.5 %) |
| Lookahead precision (%) | 23.02 | **57.68** |
| `/slab/stats` max (ms) | 967.68 | **104.27** |
| OS RAM peak (%) | 69.55 | 71.33 |
| I/O tier final | `SLOW` / 1 handle | `FAST` / 4 handles |

Sortie identique bit-à-bit sur les 160 tokens (`content_sha 37c6d495b2cbb010` des deux côtés).

## `v5.0.1` — 2026-12-24

- Version strings are split: the `slabllm-server.exe` `--version` banner still prints `SlabLLM Engine v4.2` (build `1.2.0-dev`, commit `9a8ab21`), while the live `GET /slab/stats` endpoint correctly reports `engine_version: "5.0.1"`. Do not trust the banner for the engine version; read `/slab/stats`.
- Proactive RAM yield tightened to cap−1.5 points, 1500 ms between yields, hysteresis target cap−2.2 points (72.8% at a 75% cap); hard-cap check `used_pct >= cap_pct`; +512 MiB retained non-expert mmap reserve.
- Two release binaries: AVX512-dynamic/Vulkan SHA-256 `61FFE529AC7CB44D8F13340E403F38A363FA782D50DC69516E5C281C75B5EB92`; AVX2/Vulkan SHA-256 `999FF680A6E50BD92D69E2DA28FB72F7900B5AD02A1DE6C8CC44239E6EFB4547`. Both linked with Ninja `-j 4`; CUDA toolkit/`nvcc` absent locally.
- SlabStudio-Portable v5.0.1: explicit **Compute Backend** selector (Auto / CPU / Vulkan / CUDA) validated, portable rebuilt, live `/api/slab/stats` returned `engine_version=5.0.1` against a loaded server; `/api/health` and `/` HTTP 200.
- Honest limits: Qwen3.8-177B clean 128-token run peaked **74.97%** WMI (internal sampler logged **75.2% on 3 occurrences in log**) — **FAIL** vs the requested `<=74.5%` target. CUDA untested (no local toolkit). See `PROGRESS.md` and `logs/v50_validation_20261224/FINAL_REPORT_V50.md`.

## `v5.0` — 2026-12-24

- Added v5 telemetry and routing-aware eviction/prefill logic while retaining v4.2.1 PDH handling; proactive yield at cap−3 points with +512 MiB reserve.
- Qwen3.8-177B clean runs: arena 9501.67 MiB / 9464 slots, cold load 10.73 s, PP 1.331 / 1.672 t/s, TG 0.944 / 0.969 t/s, hit 41.874% / 44.461%, peak RAM 72.62%. A separate v5 human run peaked at 72.62%, TG 0.919 t/s, answer truncated.
- QA status: OLMoE incomplete/wrong language; LFM incoherent; Granite factually incorrect; Qwen4 cold hallucinated a tool command; Qwen4 warm incomplete/overlong; Qwen177 truncated. Overall **PARTIAL / QA FAIL** — not release-ready at that stage.
- Full measurements and caveats: `logs/v50_validation_20261224/FINAL_REPORT_V50.md`.

## `v4.2` — 2026-12-23

- DeepSeek-763B era reference (PDH handling). Broken case cited at 0.685 t/s (user-provided, no raw run artifact revalidated here).

## `v4.0` — 2026-12-24

- Added automatic CPU selection for oversized models without a discrete GPU, a 75% default RAM cap, and MTP detection for supported tensor layouts.
- Added bounded Windows read-handle pooling, hardware- and budget-based IoRing sizing, and live auto-plan telemetry in `/slab/stats`.
- Preserved lazy tensor mapping, prefetch avoidance and XPF/lookahead behavior. IoRing remains opt-in.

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
- **`Muse-Glimmer-1.5-30B` (`14.61 GiB` Dense, `--max-sys-ram-pct 85`)**: **`1.88 tok/s` median** (`1.97` max = **81% of DDR4-2667 (configured) physical bandwidth ceiling**), **`4.27 tok/s` prefill**, **`22.02 GiB` (`70.1%`) RAM**.

---

## `v1.0.0` — 2026-12-21 (Initial Open-Source MIT Launch)
- `930 KB` zero-dependency pure-Rust `slab-core` runtime (`Windows AVX-512 VNNI`, `macOS Apple Silicon`, `Linux x64`).
- `54` measured runs across 4 MoE & Dense models (`Qwen3-Coder-30B` `61.3%` PC RAM vs `98%` `mmap`, `0.61 s` load, `96.9%` hit; `SpecK4` lossless dense verification `12/12`).
- Live 2-turn OpenAI + Unified-Memory MCP (`:8767`) tool calling verified at `67.8% / 66.9%` PC RAM.
