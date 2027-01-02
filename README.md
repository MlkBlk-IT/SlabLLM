# SlabLLM — CPU-Only MoE LLM Inference Engine (NVMe Direct-I/O & AVX-512)

SlabLLM is a CPU-only Mixture-of-Experts (MoE) LLM inference engine for Windows local AI. It pages experts with NVMe Direct-I/O slab I/O, runs AVX-512 raw GGUF kernels, and keeps a bounded RAM ceiling with zero dedicated GPU. It is the engine core of the SlabLLM Suite. Desktop workstation: [SlabLLM Studio](https://github.com/MlkBlk-IT/AVX512-Studio). Release archive: [HF Dataset](https://huggingface.co/datasets/MlkBlk/SlabLLM-v5.1.0-Christmas-Release). Portal: [SlabLLM Portal](https://huggingface.co/spaces/MlkBlk/SlabLLM-Portal). Hub: [mlkblk-it.github.io](https://mlkblk-it.github.io/).

<p align="center"><a href="https://github.com/MlkBlk-IT/SlabLLM/releases/tag/v5.1.0-christmas"><img src="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabstack-christmas-2026-hero.svg" alt="SlabStack Christmas Mega Release 2026 — 95B to 763B MoE on a 32GB CPU-only Laptop" width="100%" /></a></p>

> [!IMPORTANT]
> **Christmas Mega Release 2026 — the bounded-RAM CPU MoE inference engine at the core of the stack (llama.cpp / ggml, NVMe Direct-I/O slab cache, AVX-512, 0 GPU).**
> [1-Click Portable ZIP](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabStack-Christmas-2026-Windows-Portable.zip) (`111.94 MiB`, SHA-256 `7DA006EA…4649`) · [Release v5.1.0-christmas](https://github.com/MlkBlk-IT/SlabLLM/releases/tag/v5.1.0-christmas) · [Monograph EN (43 p.)](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabLLM_Complete_Monograph_2026_EN.pdf) · [Monographie FR (41 p.)](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabLLM_Monographie_Complete_2026_FR.pdf) · [Executive Brief (11 p.)](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabLLM_Executive_Brief_2026_Simple.pdf)

> **SlabLLM v5.1.0 — bounded-RAM CPU MoE inference engine (llama.cpp / GGUF / AVX512, 0 GPU).** Gemma-4-26B-A4B Q4_K_M: **20.46 t/s** prefill (+30.6%), **3.58 t/s** decode (+10.5%), **75.90%** hit rate, **71.33%** peak RAM, bit-exact.

[English](README.md) · [Français](README.fr.md)


<div align="center">

[![Release](https://img.shields.io/github/v/release/MlkBlk-IT/SlabLLM?style=for-the-badge&labelColor=0b1f4d&color=34a853)](https://github.com/MlkBlk-IT/SlabLLM/releases)
[![MIT](https://img.shields.io/badge/License-MIT-fbbc04?style=for-the-badge&labelColor=0b1f4d)](LICENSE)
[![CPU](https://img.shields.io/badge/CPU--only-tested-4285f4?style=for-the-badge&labelColor=0b1f4d)](docs/open-research/INDEX.md)
  <a href="https://github.com/MlkBlk-IT/SlabLLM/stargazers"><img src="https://img.shields.io/github/stars/MlkBlk-IT/SlabLLM?style=for-the-badge&logo=github&label=Stars&color=F59E0B&labelColor=0b1f4d" alt="GitHub stars" /></a>
</div>

**Local MoE inference with NVMe expert caching.** SlabLLM manages expert residency under a system RAM budget. The results below come from a Dell without a dedicated GPU.

## At a Glance

- Flint 40B, short prompt, 8.88 vs 4.36 tok/s stock from the v3.8 reference session. Sessions differ.
- NemoChonk 95B (`UD-Q4_K_XL`, 49.72 GiB): `3.22 t/s` short / `3.20 t/s` sustained (`v3.9` CLI), `3.10 t/s` cold (`v5.1.0` LIVE CLI, `70.2%` RAM), `2.0 t/s` TG / `7.4 t/s` PP (`71.4%` RAM) on `v5.2.0` preview GUI.
- Raw-GGUF kernel path ("R"), 0 ms repack on covered types, 32,160 reported comparisons per type. `raw_computes = 0` is a counter and does not independently prove exactness.
- Battery peak 72.9792%, rounded to 73.0%. SlabLLM Studio peaked at 71.64% in the four-engine comparison.

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/assets/slabllm-benchmarks.svg"><img src="assets/slabllm-benchmarks.svg" alt="Historical benchmark chart" width="100%" /></a>

Historical chart, with its measurement protocol in the archived benchmarks section.

## Christmas Mega Release 2026 — 24-Model Benchmark Suite + All-in-One Portable

**24 distinct models / 26 verified entries** (3.65 GiB to 311.80 GiB), measured CPU-only on a
**Dell Latitude 5420** (i7-1185G7, **31.39 GiB RAM**, **0 GPU**, $0 GPU budget):

| Model | On-disk size | Measured | Note |
|---|---|---|---|
| DeepSeek-763B (partial) | 311.80 GiB | 0.578 t/s | RAM cap 82 %, slab paging from NVMe |
| MiniMax-M3.1 428B | 180.63 GiB | 3.096 TiB NVMe streamed | 0 crash |
| Qwen3.8-177B | 103.69 GiB | 1.31–1.42 t/s | survives a 32 GB box |
| NemoChonk-95B (`UD-Q4_K_XL`) | 49.72 GiB | v3.9 CLI: 3.22 t/s · v5.1.0 LIVE CLI: 3.10 t/s cold · v5.2.0 preview GUI: 2.0 TG / 7.4 PP (71.4% RAM) | LM Studio OOM · Jan crash · Unsloth 98.23 % RAM |
| Flint-40B | — | 8.88 t/s | short prompt, stock 4.36 t/s |

**1-click all-in-one (Windows portable, 111.94 MiB, 1,283 files: 6 tools + 3 PDFs; standalone SlabLLM Studio app only is 105.03 MiB on AVX512-Studio):**
[SlabStack-Christmas-2026-Windows-Portable.zip](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabStack-Christmas-2026-Windows-Portable.zip) · start with `SlabStack-QuickSetup.exe` (English, writes `config/mcp_config.json`).
SHA-256 `7DA006EA276D1FD7A66376F000B75FDA39B5E6058B042536DB29A1B010074649` · hashes: [SHA256SUMS_CHRISTMAS_2026.txt](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SHA256SUMS_CHRISTMAS_2026.txt).

**Research PDFs (release assets):** [Monograph EN (43 p.)](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabLLM_Complete_Monograph_2026_EN.pdf) ·
[Monographie FR (41 p.)](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabLLM_Monographie_Complete_2026_FR.pdf) ·
[Executive Brief (11 p.)](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SlabLLM_Executive_Brief_2026_Simple.pdf).

**Security:** Windows Defender **0 threats found**; VirusTotal [**2/64**](https://www.virustotal.com/gui/file/7da006ea276d1fd7a66376f000b75fda39b5e6058b042536db29a1b010074649) (62/64 clean, 0 major AV detection) —
report: [SECURITY_SCAN_REPORT.md](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SECURITY_SCAN_REPORT.md) · [SECURITY.md](SECURITY.md).
VirusTotal Code Insights: *"Code analysis reveals no malicious logic, credential exfiltration, backdoor payloads, or unauthorized remote execution. Security features such as DPAPI secret storage, DLP prompt sanitization, SSRF validation for webhooks, and local process management are implemented as intended."*

Release: [v5.1.0-christmas](https://github.com/MlkBlk-IT/SlabLLM/releases/tag/v5.1.0-christmas)

## Verify / Reproduce / Peer Review

Technical report / Rapport technique · [![PDF EN](https://img.shields.io/badge/PDF-EN-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf) / [![PDF FR](https://img.shields.io/badge/PDF-FR-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf)

LM Studio vs SlabLLM Studio · [![PDF EN](https://img.shields.io/badge/PDF-EN-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf) / [![PDF FR](https://img.shields.io/badge/PDF-FR-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf)

Four engines / Quatre moteurs · [![PDF EN](https://img.shields.io/badge/PDF-EN-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf) / [![PDF FR](https://img.shields.io/badge/PDF-FR-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf)

[Open Research & Peer Review](docs/open-research/INDEX.md)

[SlabLLM Studio-Portable](https://github.com/MlkBlk-IT/AVX512-Studio/releases)

## Quick Start

[SlabLLM releases](https://github.com/MlkBlk-IT/SlabLLM/releases) · Build and inference commands are preserved below.

<details>
<summary>Architecture, kernels and history</summary>

<div align="center">


<br/>

**[English](README.md) · [Français](README.fr.md) · [Upstream `llama.cpp` Patch & RFC (`v1.1.0`)](docs/RFC_LLAMA_CPP_UPSTREAM.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks JSON](benchmarks/phase3_4models_5reps.json) · [Technical Report v3.9 (historical) EN](docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf) · [FR](docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf) · [Download Releases](https://github.com/MlkBlk-IT/SlabLLM/releases)**

<p>
  <a href="https://github.com/MlkBlk-IT/SlabLLM/releases"><img src="https://img.shields.io/github/v/release/MlkBlk-IT/SlabLLM?style=for-the-badge&labelColor=0b1f4d&color=34a853" alt="Release" /></a>
  <a href="https://github.com/MlkBlk-IT/SlabLLM/actions"><img src="https://img.shields.io/github/actions/workflow/status/MlkBlk-IT/SlabLLM/ci.yml?style=for-the-badge&label=CI+Win%2FMac%2FLinux&labelColor=0b1f4d" alt="CI" /></a>
  <a href="https://img.shields.io/badge/Binary-930_KB_%C2%B7_0_Deps-4285f4?style=for-the-badge&labelColor=0b1f4d"><img src="https://img.shields.io/badge/Binary-930_KB_%C2%B7_0_Deps-4285f4?style=for-the-badge&labelColor=0b1f4d" alt="930 KB Zero Dependencies" /></a>
  <a href="https://img.shields.io/badge/License-MIT-fbbc04?style=for-the-badge&labelColor=0b1f4d"><img src="https://img.shields.io/badge/License-MIT-fbbc04?style=for-the-badge&labelColor=0b1f4d" alt="MIT License" /></a>
  <a href="https://img.shields.io/badge/CPU_Only_%C2%B7_0_GPU-ea4335?style=for-the-badge&labelColor=0b1f4d"><img src="https://img.shields.io/badge/CPU_Only_%C2%B7_0_GPU-ea4335?style=for-the-badge&labelColor=0b1f4d" alt="0 GPU" /></a>
</p>

</div>

---

## The Problem SlabLLM Solves

Try loading a **17–19 GB GGUF** model (`Qwen3-Coder-30B-A3B`, `Nanbeige-33B`, `Muse-Glimmer-30B`) on a normal **32 GB Windows laptop without a dedicated GPU**:

- Standard `mmap` runtimes (`llama.cpp -lm mmap` + `REPACK=1`) silently fault the entire model into the OS Standby Page Cache on top of Windows + Chrome → **system RAM hits 98%**, apps stall, and cold load takes **32.5 seconds**.
- Existing NVMe weight-streaming projects (`gdsllm`, `llm_upper`, `ntransformer`) all require an **NVIDIA CUDA GPU** (GPUDirect Storage / DirectStorage CUDA interop).

**SlabLLM** ships in **two complementary MIT-licensed modes** (with full credit to `ggml-org/llama.cpp`, MIT License) so anyone can run large models safely on 16–32 GB CPU-only laptops (Windows · macOS Apple Silicon · Linux):

1. **New in `v2.0.0` — `SlabLLM Engine v2.0` (`ggml-slab` Deep Core Integration: [`engine-src/ggml-slab.cpp`](engine-src/ggml-slab.cpp) + [`patches/slabllm-v2.0-engine.patch`](patches/slabllm-v2.0-engine.patch)):** embeds Malik's bounded-RAM **NVMe Direct-I/O MoE Expert Slab Cache** (`--slab-moe-mb`), **async `OVERLAPPED` prefetch**, live OS RAM governor (`--max-sys-ram-pct`), **1h persistent NVMe KV-Cache TTL** (`--cache-disk-ttl`), and live telemetry (`GET /slab/stats` + `POST /cache/flush`) **directly inside `ggml-base` + `ggml-cpu.c` (`ggml_compute_forward_mul_mat_id`)** — preserving **100% of `llama.cpp`'s model families, quantizations, and native AVX-512 VNNI kernels**!
   - **Verified Head-to-Head on `Qwen3-Coder-30B-A3B` (`17.28 GiB` MoE, 48L × 128E top-8, `ctx 2048`, `4T`, raw JSON: [`benchmarks/slabllm_v2_vs_llamacpp.json`](benchmarks/slabllm_v2_vs_llamacpp.json))**:
     - **Standard `llama.cpp` (`--slab-moe-mb 0`, mmap)**: `30.25 s` load · **`30.86 GB` (`98.3%` PC RAM!)** · `24.54 GB` RSS · `17.64 s` cold / `5.13 s` warm (`10.74–12.77 tok/s`).
     - **`SlabLLM Engine v2.0` (`--slab-moe-mb 12288`)**: **`5.23 s` load (`5.8×` faster!)** · **`17.37 GB` (`55.3%` PC RAM — saves `13.49 GB`!)** · **`10.65 GB` RSS (`2.3×` less)** · **`17.47 s` cold (`8.69 tok/s`) / `5.09 s` warm (`10.51 tok/s`)** · `76.3%` hit rate (`199,761` RAM hits + `50,501` async OVERLAPPED prefetch hits).
     - **`SlabLLM Engine v2.0` (`--slab-moe-mb 4096`)**: **`3.45 s` load (`8.8×` faster!)** · **`13.03 GB` (`41.5%` PC RAM — saves `17.83 GB`!)** · **`5.04 GB` RSS (`4.87×` less)** · `1.23–1.71 tok/s` (honest NVMe physics when caching only 24% of experts).
   - Run [`python scripts/bench_vs_mmap.py`](scripts/bench_vs_mmap.py) (`0` deps) to benchmark your own hardware in 1 command. See [`docs/RFC_LLAMA_CPP_UPSTREAM.md`](docs/RFC_LLAMA_CPP_UPSTREAM.md).
2. **`slab-core` (`930 KB` zero-dependency pure-Rust reference runtime, archived v1.1):** standalone NVMe Direct-I/O prototype (`FILE_FLAG_NO_BUFFERING` / `F_NOCACHE` / `O_DIRECT` + `SpecK4` dense prototype).

---

## SlabLLM v5.0.1 baseline (2026-12-24, historical — A/B baseline for v5.1.0)

Version split: the `slabllm-server.exe` `--version` banner still prints `SlabLLM Engine v4.2`; the live `GET /slab/stats` endpoint reports the true `engine_version: "5.0.1"`. **Read `/slab/stats`, not the banner.**

Two flat release bundles (each `.exe` sits in the same folder as its own DLLs — no `0xC0000135`, Vulkan loads):
- `SlabLLM-v5.0.1-win-x64-avx512-vulkan.zip` — `slabllm-server.exe` SHA-256 `61FFE529AC7CB44D8F13340E403F38A363FA782D50DC69516E5C281C75B5EB92` + 21 DLLs + LICENSE + `SHA256SUMS.txt`.
- `SlabLLM-v5.0.1-win-x64-avx2-vulkan.zip` — `slabllm-server.exe` SHA-256 `999FF680A6E50BD92D69E2DA28FB72F7900B5AD02A1DE6C8CC44239E6EFB4547` + 8 DLLs + LICENSE + `SHA256SUMS.txt`.

Both bundles verified by real unzip + `slabllm-server.exe --list-devices` → `exit 0`, `Vulkan0` present. 🚫 CUDA is not built here (`nvcc` absent locally).

| Version | Model | Run | Load | Prefill (PP) | Decode (TG) | Peak RAM | Output check |
|---|---|---|---:|---:|---:|---:|---|
| `v4.2` | DeepSeek-763B (ref) | historical | — | — | `0.685 t/s` (broken case, user-cited) | — | — |
| `v5.0` | legacy MoE 1B-7B / Granite | QA battery | — | — | QA battery (incomplete/incoherent) | — | **QA FAIL** |
| `v5.0.1` | Qwen4-35B-A3B `UD-IQ2_M` (Dell, CPU) | cold | — | `6.976 t/s` | `4.576 t/s` | `63.28 %` | 132 tok, `finish=stop` |
| `v5.0.1` | Qwen3.8-177B | clean 128-tok | `16.03 s` | `1.529 t/s` | `1.189 t/s` | `74.97 %` (WMI), `75.2 %` x3 (sampler) | **FAIL** vs `<=74.5 %` target |
| `v5.0.1` | Qwen4-35B-A3B `UD-IQ2_M` (**Asus A/B/C**, RTX 3050 Ti) | A stock mmap CPU | `72.8 s` | `3.61 t/s` | `5.15 t/s` (213 tok) | `99.0 %` | coherent (213 tok) |
| `v5.0.1` | Qwen4-35B-A3B `UD-IQ2_M` (**Asus**, SlabLLM CPU) | B `--slab-moe-mb -1` | **`6.05 s` (12.0×)** | **`7.99 t/s` (2.21×)** | **`9.80 t/s` (1.90×)** | `24.4 %` post-load, `<=73.8 %` capped | identical (213 tok), hit `91.09 %` |
| `v5.0.1` | Qwen4-35B-A3B `UD-IQ2_M` (**Asus**, Vulkan) | C `-ngl 99` | `12.1 s` | `1.72 t/s` | `10.97 t/s` (2.13×) | `31.2 %`, VRAM `2361 MiB` | coherent (256 tok), hit `90.65 %` |

Asus A/B/C: i7-11800H 8C/16T, 15.73 GiB RAM, RTX 3050 Ti 4 GiB, model 24.79 GiB (= 1.58× physical RAM), `seed=42`, `temp=0`, `c=2048`. Caveats (state them): (1) Vulkan cold prefill slower than CPU (`1.72` vs `7.99 t/s`) before decode climbs to `10.97–15.75 t/s`; (2) Run C was warmed by `.slabwarm` (64 entries saved by Run B) while A/B were fully cold; (3) `n = 1` run per profile, OS RAM read from engine logs (WMI poller returned `n/a`); (4) thermal asymmetry (A after `72.8 s` at `99 %` RAM) → the `12×` is best-case-for-B / worst-case-for-A. Full text: `release/v5.0.1/asus_bench_20261224/`.

---

## SlabLLM v5.1.0 (2026-12-25, released, measured)

5 engine fixes in `engine-src/ggml/src/ggml-slab.cpp` (adaptive I/O tier on effective throughput, token-indexed `gate_mass` decay + prefill pollution filter, Markov-table lookahead with confidence circuit-breaker and non-blocking drain, RAM-cap hysteresis, mutex released around `WaitForMultipleObjects`). Version strings aligned: `--version` now prints `SlabLLM Engine v5.1.0` and `GET /slab/stats` reports `engine_version: "5.1.0"` (no more `v4.2`).

Two flat release bundles in `release/v5.1.0/dist/`:
- `SlabLLM-v5.1.0-win-x64-avx512-vulkan.zip` — `slabllm-server.exe` SHA-256 `9CA1A8DEE1D8195472C5BB7CB43CB3C1CBD7D4FE3539BA2ADAC38FB40665930C` + 22 DLLs + LICENSE + `SHA256SUMS.txt` (ZIP SHA-256 `BE8C64FA20E3231F2040976C9A4B533E4496AD58569CFA8616C8C5BFEDFE8B07`).
- `SlabLLM-v5.1.0-win-x64-avx2-vulkan.zip` — `slabllm-server.exe` SHA-256 `AB7218AD3AB2650563B93CA3635C18E068FE8C612C4E9AFDF74D97D297502D9D` + 8 DLLs + LICENSE + `SHA256SUMS.txt` (ZIP SHA-256 `5EE317549D6AA09E8A5C86914ECB4B8032AC8C643B91877BAA3B11DB1671FBD9`).
- Key DLLs (AVX-512 build): `ggml-base.dll` `37F6ED1E49831D59F0DD2D18BF96B51E8F91DF1CE70932300C3C2D43FFFEB8B3`, `llama-common.dll` `7001DE7FFDC828B957F22340CAB6EDD6900694782B4AEFA847769A4905E2DFFE`, `llama-server-impl.dll` `D230663307E37FE0E1A5BB404B64475C1F00BC28FB159C9859A5D5988E4409E5`. Full list: `release/v5.1.0/SHA256SUMS.txt`.
- Smoke test: `--version` → `SlabLLM Engine v5.1.0`, `/health` HTTP 200, `/slab/stats` `engine_version: "5.1.0"`, 0 process left. 🚫 CUDA not built here (`nvcc` absent locally).

Same-host A/B vs v5.0.1 baseline (`-c 8192`, Gemma-4-26B-A4B Q4_K_M, `temp=0`, `seed=42`, `n_predict=160`, `--max-sys-ram-pct 75`, n=1 per side): prefill `15.669 → 20.456 t/s` (+30.6 %), decode `3.239 → 3.580 t/s` (+10.5 %), hit rate `70.61 → 75.90 %` (+5.29 pts), NVMe read traffic `−21.6 %`, `/slab/stats` worst latency `967.68 → 104.27 ms`, RAM peak `69.55 → 71.33 %`, identical 160-token output (`content_sha 37c6d495b2cbb010`). Full table and caveats: [`BENCHMARK_V5_1_AB.md`](BENCHMARK_V5_1_AB.md).

---

## SlabLLM v3.9 (2026-12-23, historical, measured)

Engine state: branch `main`, built with Clang/LLVM 23.1.7, 14 `ggml-cpu-*.dll`, 0 `libomp140` imports, server SHA-256 `CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5`.

Test machine: Dell Latitude 5420, Core i7-1185G7, 32 GB RAM, no discrete GPU, Windows 11, CPU only, 4 threads, `temperature=0`, `top_k=1`, `seed=42`, 64 generated tokens. RAM cap 75 %. One run per line unless stated. Raw data: `benchmarks/v39/` in the development tree (not yet published in this repository).

| Model | Run | SlabLLM v3.9 decode | Reference decode | Peak RAM | Output check |
|---|---|---:|---:|---:|---|
| Flint 40B `Q4_K_M` | short prompt | `8.88 tok/s` | `4.36 tok/s` stock `llama.cpp` (v3.8 session) | `71.7 %` | identical to stock, logprob diff `0.000000` |
| Flint 40B `Q4_K_M` | long prompt (~3,100 tokens) | `7.25 tok/s`, TTFT `68.1 s` | `4.51 tok/s`, TTFT `144.4 s` stock (v3.8 session) | `72.2 %` | identical to stock |
| NemoChonk 95B `UD-Q4_K_XL` (49.72 GiB, 2 splits) | v3.9 CLI short / sustained | `3.22` / `3.20 tok/s` | v5.1.0 LIVE CLI: `3.10 t/s` cold (`70.2%` RAM); v5.2.0 preview GUI: `2.0 TG / 7.4 PP` (`71.4%` RAM) | `72.0` / `72.2 %` | identical to v3.8 and to the repack path |
| Qwen4-35B-A3B `UD-IQ2_M` | short / long | `4.77` / `4.58 tok/s` | `5.04` / `4.61 tok/s` stock, same session | `54.8` / `69.9 %` | identical to stock, logprob diff `0.000000` |
| Qwen3-Coder-30B-A3B | short / long | `13.09` / `6.17 tok/s` | `11.42` / `6.02 tok/s` v3.8, same session | `62.2` / `72.1 %` | identical to v3.8 (short) |

What changed since v3.8:

- **Raw GGUF kernels with the stock float order ("R")** for `Q4_K`, `Q2_K`, `Q4_0`, `IQ4_NL`, `MXFP4`. Experts are computed straight from the GGUF bytes, so repack time is `0 ms`. Unit test: `32,160` comparisons per type against the stock repacked kernel, `0` differences, on the `icelake`, `skylakex` and `haswell` builds (`Q2_K` is not repacked on `haswell`). `raw_computes = 0` on every run.
- **Gate + up fusion, level 1**: the second `MUL_MAT_ID` of a pair reuses the quantized input and the routing of the first. Active on Flint, Qwen4, Qwen3-Coder and LFM2.5. Its own speed gain has not been isolated yet.
- **Slot table hash fix**: the old hash kept only the expert index, so each lookup walked long chains on thread 0 while the other threads waited. Qwen4 decode went from about `-27 %` against stock (v3.8) to `-5.4 %` (short) and `-0.7 %` (long) in the same session.
- **RAM**: highest peak over the whole battery `72.9 %`. A 24 MiB arena (34 slots) ran Flint without a crash. Dynamic trim returns cold slots with `MEM_DECOMMIT` when RAM goes above the cap. This was measured on a 32 GB laptop; a 16 GB machine has not been tested.

Technical report: [`SlabLLM_Technical_Report_v3.9_EN.pdf`](docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf) · [`SlabLLM_Technical_Report_v3.9_FR.pdf`](docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf).

### Known Limits & Roadmap

- **Flint long prompt, disk anomaly**: 3 runs gave `3.53`, `7.25` and `7.12 tok/s`. The slow run spent `11.5 s` waiting on reads during decode, against about `2.4 s` for the others. Cause not identified yet.
- **Cold start on short prompts**: Qwen4 short prefill `8.89 tok/s` against `14.06 tok/s` stock; LFM2.5 short TTFT `1.56 s` against `0.96 s` stock.
- **NemoChonk 95B**: no stock reference, because the model is larger than RAM. Checks are internal only (v3.8, repack path).
- **Measurement noise**: the dense control model varied by `-3.4 %` to `+3.8 %` between two identical runs. Smaller gaps are not significant.
- **Historical roadmap (v3.9 era)**: `v3.9-b` (Qwen4 decode misses and prefill, selective repack for hot Q4_K experts, raw kernels for IQ2/IQ3) → `v4.0` hybrid on the Asus laptop (16 GB RAM / 4 GB VRAM, not measured) → `v1.0` production after multi-disk qualification.

---

## Verified Measured Benchmarks (0 GPU · 1 Warmup + 5 Repetitions)

> **Test Rig (100% Real Hardware):** Dell Latitude 5420 · Intel Core `i7-1185G7` (4C/8T, AVX-512F + AVX-512 VNNI) · 32 GB DDR4-2667 (configured; mixed 2667+3200 DIMMs) (`31.39 GB` usable, **0 dedicated GPU**) · Kingston `SNV3S1000G` PCIe Gen3 NVMe · Windows 11 · `threads=4`, `max_ctx=512`, `temp=0`.  
> **Thermal & Leak Proof:** Kingston NVMe SMART cooled **`64 °C → 68 °C → 53 °C` (`Wear 0%`)** across 54 consecutive inference runs; total PC RAM returned cleanly to **`25.5%`** on exit.

<p align="center">
  <a href="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-benchmarks.svg"><img src="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-benchmarks.svg" width="100%" alt="SlabLLM Measured 4-Model Benchmark Chart" /></a>
</p>

| Model (Size on NVMe) | Mode / RAM Policy | Cold Load (ms) | Prefill (tok/s) | Decode (tok/s) | NVMe I/O (MB/tok) | Total PC RAM (Engine) | Cache / Verification |
|---|---|---:|---:|---:|---:|---:|---|
| *Ref: `llama.cpp b13559` (`Qwen3-30B`, 1 run)* | `-lm mmap` | `32,517` *(wall)* | `3.23` | `8.79` | *unbounded mmap* | **`98.0%`** *(saturated)* | `REPACK=1`, unbounded |
| **Qwen3-Coder-30B-A3B** (`17.28 GB` MoE) | **`Adaptive+Grouped @ 70% Cap`** | **`609.0`** *(53×)* | **`4.40 ± 0.28`** *(+36%)* | **`5.66 ± 1.14`** *(max `6.78`)* | **`32.4`** | **`61.3%`** (`13.18 GB`) | **`96.9%` hit** |
| **Qwen3-Coder-30B-A3B** (`17.28 GB` MoE) | `LRU @ 70% Cap` | `606.9` | `3.65 ± 0.41` | `4.91 ± 0.43` | `32.4` | **`62.8%`** (`12.69 GB`) | `96.9%` hit |
| **Qwen3-Coder-30B-A3B** (`17.28 GB` MoE) | `Adaptive @ 6 GB Low-RAM` | `610.9` | `4.61 ± 0.08` | `2.35 ± 0.05` | `451.5` | **`45.6%`** (`5.90 GB`) | `59.9%` hit · `66.9%` on SSD |
| **MiniCPM5-15B-A2.5B** (`8.49 GB` MoE) | `Adaptive @ 4 GB NVMe-First` | `700.9` | `2.78 ± 0.79` | `3.98 ± 1.31` | `183.6` | **`41.4%`** (`3.89 GB`) | `78.2%` hit · `55.4%` on SSD |
| **MiniCPM5-15B-A2.5B** (`8.49 GB` MoE) | `Adaptive @ 70% Cap` | `707.2` | `3.28 ± 0.35` | **`5.72 ± 0.15`** | `39.7` | **`47.6%`** (`9.08 GB`) | **`95.0%` hit** |
| **Nanbeige-4.3-33B** (`18.67 GB` **Dense**) | `PingPong @ 70% Cap` (std) | `8,783` | `1.30 ± 0.05` | `0.20 ± 0.01` | `7,818.8` | **`66.7%`** (`11.36 GB`) | `29/52` RAM · `23` SSD |
| **Nanbeige-4.3-33B** (`18.67 GB` **Dense**) | **`PingPong + SpecK4 @ 70% Cap`** | `9,628` | `1.47 ± 0.18` | **`0.83 ± 0.04`** *(×4.15)* | **`1,365.4`** *(÷5.7)* | **`66.2%`** (`12.33 GB`) | **`12/12` lossless** |
| **Muse-Glimmer-30B** (`14.61 GB` **Dense**) | `PingPong @ 70% Cap` (std) | `10,664` | `1.76 ± 0.04` | `0.79 ± 0.05` | `1,557.8` | **`69.3%`** (`13.03 GB`) | `49/52` RAM · `3` SSD |
| **Muse-Glimmer-30B** (`14.61 GB` **Dense**) | **`PingPong + SpecK4 @ 70% Cap`** | `11,092` | `1.79 ± 0.10` | **`1.46 ± 0.03`** *(×1.85)* | **`155.8`** *(÷10)* | **`69.2%`** (`13.80 GB`) | **`12/12` lossless** |

*Full raw per-run JSON: [`benchmarks/phase3_4models_5reps.json`](benchmarks/phase3_4models_5reps.json). Reproduce on your own machine with [`bench/run_benchmarks.ps1`](bench/run_benchmarks.ps1).*

---

## Proof Card (`v5.1.0`)

<p align="center">
  <a href="assets/proof-v510.svg"><img src="assets/proof-v510.svg" width="100%" alt="SlabLLM v5.1.0 — same-host A/B vs Baseline v5.0.1: PP +30.6%, TG +10.5%, hit rate 75.90%, RAM peak 71.33%, bit-exact" /></a>
</p>

<p align="center">
</p>
<p align="center">
</p>

- **Verified End-to-End OpenAI + Live MCP Tool Call ([`benchmarks/mcp_tool_call_proof.json`](benchmarks/mcp_tool_call_proof.json)):** `slab-core serve` running `Qwen3-Coder-30B-A3B` (`17.28 GB`) at `--max-sys-ram-pct 70` emitted structured OpenAI `tool_calls` (`unified_memory_health({})`, **`650.8 ms` load**, **`6.31 tok/s` prefill**, **`67.8%` PC RAM**), queried the live local **Unified-Memory MCP (`:<MCP_PORT>`, HTTP 200: `101/101` Qdrant-synced memories, `1.18–1.21 ms` p50)**, and synthesized the final health report on Turn 2 (**`95.6%` decode cache hit**, **`49.77 MB/tok` NVMe**, **`66.9%` PC RAM**).

---

## Key Innovations

1. **Zero-OS-Cache Direct-I/O (`FILE_FLAG_NO_BUFFERING` / `F_NOCACHE` / `O_DIRECT`)** — Every pinned weight, on-demand `token_embd` row (`4 KB` read frees `700–980 MB` RAM!), cold dense layer, and MoE expert bypasses the OS Standby / Unified Buffer Cache. Zero double-buffering, zero surprise 98% RAM spikes.
2. **Live System-RAM Guard (`--max-sys-ram-pct 70`)** — Queries live OS free RAM (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on Linux, `sysctl` on macOS) before allocating the aligned slab so your OS always keeps `30%` free.
3. **Adaptive MoE Expert Cache + Block-Grouped Prefill** — LFU-Decay + layer-weighted victim selection + Q=8 async Direct-I/O batching + grouping prompt tokens by shared expert ID (reading each activated expert at most once per layer → **+36% faster prefill than `llama.cpp b13559`** on `Qwen3-30B-A3B`).
4. **Dense Models > RAM Without Magic Claims** — Double-buffered asynchronous Ping-Pong NVMe streaming overlapped with AVX-512 VNNI compute + **Lossless Prompt-Lookup Multi-Token Verification (`--speculate-k 4`)**: reads cold NVMe layers **once** to greedily verify up to `5` tokens simultaneously (**÷5.7 to ÷10 NVMe I/O per token, ×1.85 to ×4.15 decode speedup, bit-identical output**).
5. **Hardware AVX-512 VNNI (`_mm512_dpbusd_epi32`) + Lock-Free Worker Pool** — `Q4_K × Q8_K` and `Q6_K × Q8_K` verified against scalar reference (`0.10%` and `0.23%` relative error via `slab-core self-test`), plus `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q5_K`.
6. **Built-In OpenAI + MCP Tool-Calling Server (`slab-core serve`)** — Loopback-hardened HTTP/1.1 server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` JSON & SSE) with native `<tool_call>` parsing into standard OpenAI `tool_calls`, verified live against **[Unified-Memory MCP](https://github.com/MlkBlk-IT/unified-agent-env)** and integrated as a first-class engine in **[SlabLLM Studio](https://github.com/MlkBlk-IT/AVX512-Studio)**.

---

## Quick Start

### Option 1 — Download Prebuilt Binary (Windows x64 · macOS arm64 · Linux x64)
Download the latest release from **[GitHub Releases](https://github.com/MlkBlk-IT/SlabLLM/releases)** and verify `SHA256SUMS.txt`.

### Option 2 — Build from Source (Zero External Dependencies, ~15 Seconds)
```bash
git clone https://github.com/MlkBlk-IT/SlabLLM.git
cd SlabLLM/crates/slab-core
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/slab-core self-test
```

### Run CLI Inference or Local OpenAI + MCP Server
```bash
# 1. Inspect any GGUF model & compute exact RAM / NVMe placement plan
slab-core inspect Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --ram-budget-gb 12.0

# 2. Run a 17 GB MoE model strictly under 70% total PC RAM
slab-core infer-moe Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf \
  --prompt "Explain Direct-I/O NVMe caching in 3 bullets." \
  --max-tokens 64 --max-sys-ram-pct 70 --mode adaptive --threads 4

# 3. Run an 18.7 GB Dense model with Ping-Pong NVMe + Lossless Speculative Verification
slab-core infer-dense Nanbeige4.3-33B-Q4_K_M.gguf \
  --prompt "Summarize: ..." --max-tokens 64 --max-sys-ram-pct 70 --speculate-k 4 --threads 4

# 4. Launch OpenAI-compatible + MCP Tool-Calling local server on the loopback interface
slab-core serve Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --port 1236 --max-sys-ram-pct 70 --threads 4
```

---


</details>

<details>
<summary>Previous versions and roadmap</summary>

## Architecture Support & Transparent Roadmap

### Supported Natively in `slab-core v1.0.0` (Verified Bit-Exact)
- **Architectures (4):** `qwen3moe` (Qwen3 MoE), `minicpm5_moe` (MiniCPM5 MoE), `llama` (Llama / Nanbeige Dense), `muse-glimmer` (Muse-Glimmer Dense).
- **Quantizations (9):** `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.

### Roadmap to Universal Open-Weight Coverage (`v1.1` → `v1.2`)
Rather than manually rewriting 60+ rapidly evolving model graphs in Rust, **`v1.1`** brings the `SlabLLM` Direct-I/O + bounded-RAM allocator directly to an upstream **`ggml` / `llama.cpp` (MIT)** backend patch — unlocking **100% of open-weight families** (`Qwen`, `Meta Llama`, `GPT-OSS`, `Kimi`, `Mistral/Mixtral`, `DeepSeek V2/V3/R1`, `LFM2`, `GLM-4`, `Gemma 2/3/4`, `Inkling`, `Nemotron-H`, `Granite`, `Phi`, `Ernie`, `Laguna`, `MiniMax`) and **all quantizations including `MXFP4` and `IQ1..IQ4`** across **Windows AVX-512, macOS Metal/Apple Silicon, and Linux**.

*(Inside **[SlabLLM Studio](https://github.com/MlkBlk-IT/AVX512-Studio)**, `SlabLLM` is already wired as a native `EngineAdapter` with automatic fallback to `llama.cpp` for models outside `v1.0`'s native list.)*

---

## Part of the MlkBlk-IT Unified Local-First AI Ecosystem

- **[SlabLLM](https://github.com/MlkBlk-IT/SlabLLM)** *(MIT)* — Direct-I/O NVMe + Bounded-RAM CPU LLM Runtime (this repo)
- **[Smart MCP Router](https://github.com/MlkBlk-IT/Smart-MCP-Router)** *(MIT)* — 6-Tool Frozen-Prefix Local MCP Meta-Router (`2,979 B` KV-locked prefix, `98.8%` startup schema reduction versus the documented 121-tool config)
- **[Unified Memory MCP](https://github.com/MlkBlk-IT/Unified-Memory-MCP)** *(MIT)* — Shared Multi-Agent SQLite FTS5 + Qdrant 384D ONNX Memory Bus (`1.18–1.21 ms` p50, `48.6 MB` RSS, live-verified with SlabLLM)
- **[SlabLLM Studio](https://github.com/MlkBlk-IT/AVX512-Studio)** — Windows Desktop AI Workstation & Always-On Gateway powered by SlabLLM
- **[ACT-AI](https://github.com/MlkBlk-IT/ACT-AI)** — Local AI Model Discovery, Hardware Fit & Supply-Chain Auditor (`Grade A–F`)
- **[Aurora](https://github.com/MlkBlk-IT/aurora-android)** — Native Kotlin/Compose Android Client for Hermes Agent

---

<sub>Vision, systems architecture, orchestration & empirical verification by **Malik Belkacemi ([MlkBlk-IT](https://github.com/MlkBlk-IT))** — IT student in Montréal (`0 GPU`, `$0` budget, AI-assisted & benchmark-verified). MIT License.</sub>


</details>

---

## Ecosystem & Topics

Part of the **[MlkBlk-IT local-first AI stack](https://github.com/MlkBlk-IT)** — CPU-only, 0 GPU, verified runtime numbers.

- **[SlabLLM](https://github.com/MlkBlk-IT/SlabLLM)** `v5.1.0` — bounded-RAM NVMe MoE engine (`+30.6%` prefill, `75.90%` hit rate)
- **[SlabLLM Studio](https://github.com/MlkBlk-IT/AVX512-Studio)** `v6.4.1` — CPU-first Windows LLM workstation & gateway
- **[Smart-MCP-Router](https://github.com/MlkBlk-IT/Smart-MCP-Router)** `v3.5.0` — `98.8%` startup schema reduction versus the documented 121-tool config
- **[Unified-Memory-MCP](https://github.com/MlkBlk-IT/Unified-Memory-MCP)** `v1.0.0` — shared memory bus (`SQLite FTS5` + `Qdrant 384D`)
- **[ACT-AI](https://github.com/MlkBlk-IT/ACT-AI)** `v3.3.1 Free Complete` — `3,066` open-weights catalog & supply-chain audit

Topics: `#local-llm` `#cpu-inference` `#zero-gpu` `#model-context-protocol` `#ai-agents` `#rag` `#open-source` `#windows` `#llama-cpp` `#gguf`
