# Platform 360° and SlabLLM: Hardware-Aware MoE Streaming on Commodity Laptops

**Subtitle:** Open research monograph on measured 177B inference, Windows I/O limits, and the v4.1 closed-loop design  
**Document ID:** SLABLLM-P360-MONO-2026-12-24-EN  
**Author:** Malik Belkacemi (MlkBlk-IT), Montreal, Canada  
**Date:** December 24, 2026  
**Edition:** EN  
**Classification:** Open Research Monograph — 0 GPU / $0 Budget

## 1. Title Page

This monograph records what was measured on one Dell Latitude 5420, what failed, and what remains a design. Every quantitative claim is tagged [MEASURED], [DESIGN / IN-PROGRESS], or [MODELED].

## 2. Preface

Frontier Mixture-of-Experts models in the 177B–763B class do not fit in the RAM of ordinary laptops. The engineering problem is narrower than a hardware upgrade. A machine with no discrete GPU, a fixed DRAM budget, and a shared storage controller must keep Windows usable while only the active experts are read from disk.

The work collected here was done on a $0 project budget. The target machines include current 32 GiB laptops and older systems with less memory. The design requirement is to serve unmodified GGUF weights without writing a second copy of those weights back to NVMe. That write claim is not yet backed by a hardware write-counter measurement on the 177B path.

## 3. Table of Contents

1. Title Page
2. Preface
3. Table of Contents
4. Executive Presentation and Synthesis
5. Chronological History
6. Deep Technical Explanation and Empirical Analysis
7. SlabLLM v4.1 Closed-Loop Engine and Universal Auto-Tuner
8. Critical Annotations and Engineering Caveats
9. Predictions, Future Directions, and Actionable Roadmap
10. Technical Glossary
11. Resources, Verified Sources, Mentions, and 57-File Inventory
12. License and Reproducibility Statement

## 4. Executive Presentation and Synthesis

Platform 360° is the local stack around SlabLLM: SlabStudio, Smart-MCP-Router, Unified-Memory-MCP, and related loopback services. SlabLLM keeps expert tensors on storage and reads them into a bounded RAM slab.

Key figures at a glance:

| Item | Value | Tag |
| --- | --- | --- |
| Host | Dell Latitude 5420, i7-1185G7, 31.39 GiB, 0 discrete GPU | [MEASURED] |
| Qwen3.8 177B cold load | 8.26 s | [MEASURED] |
| 177B token generation | 1.31–1.42 t/s over 5/5 runs | [MEASURED] |
| 177B prompt processing | 2.28–2.90 t/s | [MEASURED] |
| 177B hit rate | 46.10%–57.23% | [MEASURED] |
| Peak sampled RAM | ≤ 74.97% | [MEASURED] |
| Four-handle NVMe probe | 1,258 → 2,630 MB/s, +109% | [MEASURED] |
| Telemetry CPU average | 15.60% | [MEASURED] |
| USB write vs NVMe write latency | 72.97 ms vs 0.116 ms, about 630× | [MEASURED] |
| v4.1 token-rate gain | Not yet benchmarked | [DESIGN / IN-PROGRESS] |
| 177B modeled v4.0+v4.1 range | 1.90–2.35 t/s | [MODELED] |

## 5. Chronological History

The 24-hour corpus reconstructs this sequence.

- **v3.5 / v3.6-step4.** The v3.6-step4 report cover records Flint 40B preview load 10.2× faster at an 80% cap, 7.6× at 75%, and peak RAM from 99% to 66%. [MEASURED], historical.
- **v3.9, December 23.** Raw kernels, gate/up fusion, and fixes A–F. Battery peak RAM 72.87%–73.0%. Flint short decode 8.879 t/s. Four-engine comparison: SlabStudio generated on 3/3 models; LM Studio, Jan, and Unsloth each generated on 1/3. [MEASURED]
- **177B abort, December 23 23:49.** Load watchdog hard-aborted at 95.97% RAM. No generation table. [MEASURED]
- **Defender ceiling.** A later note recorded that a Defender exclusion alone left NVMe throughput at 1,100–1,121 MB/s. The ceiling was single-handle serialization, not scanning. [MEASURED]
- **Static trim rollback.** A trim experiment was rolled back after a 75.26% RAM sample. Trim changes were not retained. [MEASURED]
- **v4.0, December 24.** Official 177B series: 5/5 PASS, cold load 8.26 s, tg 1.31–1.42 t/s. [MEASURED]
- **Four-handle pooling.** Raw probe 1,258 → 2,630 MB/s. Token-rate rerun still pending. [MEASURED] for I/O; token-rate effect [DESIGN / IN-PROGRESS].
- **v4.1.** Closed-loop RAM, latency, and prefetch design. No clean token-rate table yet. [DESIGN / IN-PROGRESS]

Dead ends retained in the record: the December 23 177B load abort; the Flint long 3.532 t/s I/O anomaly; Qwen4 remaining below stock; LM Studio AVX2 client estimates that are not comparable to server timings.

## 6. Deep Technical Explanation and Empirical Analysis

### 6.1 Experimental platform and 177B mega-test

[MEASURED] Host: Dell Latitude 5420, Intel Core i7-1185G7, 4 cores / 8 threads, AVX-512 VNNI, 31.39 GiB RAM, Kingston NV3 1 TB, Windows 11, CPU-only. Model: Qwen3.8-Flash-Next, about 177B, UD-Q4_K_XL, 103.68 GiB, 512 experts / 10 active.

Memory speed is unresolved across sources: the v3.9 report states DDR4-3200; the v4.1 paper states DDR4-2667; the 177B megatest states capacity only.

| Run | TTFT ms | pp t/s | tg t/s | RAM % | WS GiB | Hit % | NVMe MB/s | Repack ms | Raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 29,794 | 2.32 | 1.35 | 74.97 | 11.99 | 46.10 | 1,120.63 | 0.00 | 0 |
| 2 | 14,113 | 2.35 | 1.35 | 74.95 | 12.05 | 52.31 | 1,120.35 | 0.00 | 0 |
| 3 | 14,921 | 2.84 | 1.33 | 74.71 | 12.43 | 52.10 | 1,112.27 | 0.00 | 0 |
| 4 | 15,255 | 2.90 | 1.42 | 74.09 | 12.69 | 57.23 | 1,102.89 | 0.00 | 0 |
| 5 | 14,193 | 2.28 | 1.31 | 74.87 | 12.70 | 51.86 | 1,099.82 | 0.00 | 0 |

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart1_qwen38_177b_5run.png"><img src="charts/chart1_qwen38_177b_5run.png" alt="Chart 1" width="100%" /></a>

RAM peaks are 1-second samples. Physical NVMe write delta was not measured. The series predates four-handle pooling.

### 6.2 Windows single-handle serialization

[MEASURED] Observed 177B NVMe bandwidth stayed at 1,099.82–1,120.63 MB/s. A Defender exclusion alone did not raise that ceiling. A later probe measured 1,258 MB/s on one handle and 2,630 MB/s with four-handle pooling, +109%. IoRing remains opt-in. This is raw throughput, not tokens per second.

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart2_nvme_4handle.png"><img src="charts/chart2_nvme_4handle.png" alt="Chart 2" width="100%" /></a>

### 6.3 Live multi-bus telemetry

[MEASURED] Window: 30 samples over 58.48 s during concurrent download and external copy.

| Counter | Value |
| --- | --- |
| CPU average / peak | 15.60% / 29.50% |
| DPC + interrupt | 0.84% + 0.62% |
| Available memory | 16,965–17,602 MiB |
| Standby Normal / Core | 16.53 GiB / 75 MiB |
| Modified pages | 102 MiB average / 242 MiB peak |
| Pages Input/s | 4,681 average / 12,070 peak |
| NVMe read / write latency | 0.315 ms / 0.116 ms |
| USB read latency | 2.804 ms |
| USB write latency | 72.97 ms average / 88.06 ms p95 |

The telemetry table does not record an Active-memory counter. Chart 3 therefore plots only the recorded standby and modified counters. 75 MiB is 0.073 GiB; 102 MiB is 0.100 GiB.

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart3_latency_ram.png"><img src="charts/chart3_latency_ram.png" alt="Chart 3" width="100%" /></a>

C: and D: share one NVMe controller. During the same class of load, one download path fell from 130 MB/s to 13.9 MB/s, and one USB copy path fell from 32.3 MB/s to 17.8 MB/s after SLC saturation. A static ETA cannot track that change.

### 6.4 Platform 360° ecosystem

| Component | Recorded state | Tag |
| --- | --- | --- |
| SlabStudio v6.4.0 | Named in the December 24 README and changelog | Documented |
| Portable SHA256SUMS | 1,075 non-empty lines counted; per-file re-hash not rerun here | Line count [MEASURED] |
| Smart-MCP-Router v3.4.0 | README and changelog dated December 24; dashboard on 8788 | Documented |
| Unified-Memory-MCP | README records 101/101 Qdrant sync, recall p50 1.18–1.21 ms | Documented in README |
| LoFT / LOFT_micro | No markdown or PDF in the 24-hour window | No 24 h metric |
| 98.6% schema savings | Profile claim; not recomputed here | NON VÉRIFIÉ |
| 172=172 Qdrant sync | Profile claim; Unified-Memory README says 101/101 | NON VÉRIFIÉ |

Loopback ports recorded in local public files: 1235 inference, 8767 Unified-Memory, 8788 Smart-MCP-Router, 8787 optional hub delegate disabled, 16333 Qdrant, 20128 OmniRoute. No live port probe was run for this monograph.

## 7. SlabLLM v4.1 Closed-Loop Engine and Universal Auto-Tuner

[DESIGN / IN-PROGRESS]

- Elastic standby-aware RAM controller: do not double-count standby pages, do not purge the operating-system cache, reserve max(512 MiB, 5% of RAM), yield when Pages Input/s exceeds 2,000.
- Closed-loop QPC p50/p95 latency controller and 32 × 4 KiB boot micro-probe. Tiers: below 1.5 ms, 1.5–10 ms, above 10 ms. C: and D: treated as one controller. Cold streams use FILE_FLAG_NO_BUFFERING.
- CPU compute and PCIe DMA overlap, N+1 route-predicted prefetch, DeepSeek-V4.1-Flash 763B lazy Engram window.
- Companion SlabStudio hardware_probe and tuning_policy for 4–32+ GiB hosts. Specified, not benchmarked in this corpus.

## 8. Critical Annotations and Engineering Caveats

> **Annotation — Amdahl bound.** Token rate remains limited by expert misses, DDR4 traffic, and routing. A raw-read gain of +109% does not imply a +109% token-rate gain.

> **Annotation — unverified runtime claims.** This monograph does not treat “v4.1 compiled with 0 warnings” as a verified result. No compiler log for that claim was present in the allowed SlabLLM documentation used here. Live MoE smoke and bench after the v4.1 controls remain pending.

> **Annotation — shared C:/D: paging.** C: and D: share one NVMe controller. Pages Input/s of 4,681 average and 12,070 peak show that the host was already taking hard faults during the telemetry window. A RAM policy that ignores that counter can convert cache pressure into disk latency.

> **Annotation — sample limits.** One machine, one quantization, five runs, 1-second RAM samples. No independent reproduction is recorded.

## 9. Predictions, Future Directions, and Actionable Roadmap

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart4_amdahl_envelope.png"><img src="charts/chart4_amdahl_envelope.png" alt="Chart 4" width="100%" /></a>

| Target | Value | Tag |
| --- | --- | --- |
| 177B measured baseline | 1.31–1.42 t/s | [MEASURED] |
| 177B v4.0+v4.1 range | 1.90–2.35 t/s | [MODELED] |
| 177B ceiling on this host | ~2.40–2.65 t/s | [MODELED] |
| DeepSeek 763B first boot | 0.45–0.85 t/s | [MODELED] |

colibri, slotstream, and neutron42-jp are named as hardware context only. The corpus contains no verified token-rate measurement for those projects, so Chart 4 does not plot invented reference bars.

Roadmap:

1. Clean 177B benchmark after the model volume is idle, with four-handle reads and v4.1 controls.
2. DeepSeek-V4.1-Flash 763B first boot on an idle disk.
3. SlabStudio auto-tuner implementation and measurement on 4–32+ GiB hosts.
4. Legacy 4–8 GiB laptop validation. Not measured in this corpus.
5. Physical NVMe write-delta measurement before generalizing a zero-write claim.

## 10. Technical Glossary

| Term | Definition |
| --- | --- |
| MoE | Mixture-of-Experts: only a subset of expert weights is used for each token. |
| Engram | DeepSeek-V4.1 auxiliary parameter set; the 763B figure cited here is 552B MoE + 196B Engram. |
| XPF | Expert prefetch submissions recorded in the 177B run table. |
| Lookahead | Speculative expert reads issued ahead of demand; counted per run in the mega-test. |
| QPC | QueryPerformanceCounter, the Windows high-resolution timer used for latency samples. |
| DPC/IRQ | Deferred procedure call and interrupt time; kernel overhead counters. |
| Standby Cache | Reclaimable file-cache pages. Not the same as free anonymous RAM. |
| Modified Page List | Dirty pages waiting to be written back. |
| Pages Input/s | Hard page-in rate; a pressure sensor for disk-backed memory demand. |
| FILE_FLAG_NO_BUFFERING | Windows open flag that bypasses the file cache for aligned direct reads. |
| VirtualLock | Pins a RAM range so the operating system does not page it out. |
| IoRing | Windows I/O ring API; opt-in in the current SlabLLM path. |
| SLC Cache | Fast write cache on some SSDs; throughput falls after it fills. |
| UAS/xHCI | USB Attached SCSI over the USB host controller. |
| Amdahl's Law | Speedup is limited by the fraction of work that is not improved. |

## 11. Resources, Verified Sources, Mentions, and Complete 57-File Inventory

Verified URL present in local SlabLLM documentation: https://github.com/MlkBlk-IT/SlabLLM and https://github.com/MlkBlk-IT.

The 24-hour corpus names colibri, slotstream, neutron42-jp, Unsloth, Qwen3.8-Flash-Next, and DeepSeek-V4.1-Flash. It does not record verified public URLs for those external projects. This monograph therefore cites the names only.

Acknowledgments: llama.cpp / ggml authors; the desktop engines used in the December 23 comparison; local open-source components named above.

Inventory window: since 2026-12-23 03:45. Paths are workspace-relative.

| Origin | Path | Timestamp | SHA-256 | Status |
| --- | --- | --- | --- | --- |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.6-step4_EN.pdf | 2026-12-23 05:51:40 | 4be1393a6820a6d17b2a78d68af1652d00c31b47c81d92ac3ef0b69a84e2b96f | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.6-step4_FR.pdf | 2026-12-23 05:51:40 | e3a5a0ed52f69308b5652d38b69aaa92b1e9768a97292febf1359ed771d50637 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/backup_v36_step4/SlabLLM_Technical_Report_v3.6-step4_EN.pdf | 2026-12-23 05:51:40 | 4be1393a6820a6d17b2a78d68af1652d00c31b47c81d92ac3ef0b69a84e2b96f | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/backup_v36_step4/SlabLLM_Technical_Report_v3.6-step4_FR.pdf | 2026-12-23 05:51:40 | e3a5a0ed52f69308b5652d38b69aaa92b1e9768a97292febf1359ed771d50637 | Excluded-duplicate |
| unknown | AVX512-Studio/benchmarks/v39/WAKEUP_REPORT_V39.md | 2026-12-23 13:10:10 | 2e9e28296696f851b41a26aaf2fa3e2c0c202035df5d253defe6c71dd7a360d2 | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf | 2026-12-23 13:33:04 | 3c267c3256dd78d7947c4d6d096fccc2ad63c6f8d28eee70dea895c1503cdaf7 | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf | 2026-12-23 13:33:04 | f9c88efbbb25c5a34932f3a88c21116f6fa8c23d12d9cf6f0b70e269a6621ae3 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf | 2026-12-23 13:33:04 | 3c267c3256dd78d7947c4d6d096fccc2ad63c6f8d28eee70dea895c1503cdaf7 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf | 2026-12-23 13:33:04 | f9c88efbbb25c5a34932f3a88c21116f6fa8c23d12d9cf6f0b70e269a6621ae3 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.md | 2026-12-23 16:22:02 | 862036498a68f6105d0ee0bf225478c076c2cde0a5c8d2096e0c3fbdc1cf77a9 | Merged |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.md | 2026-12-23 16:21:48 | f10224a76a8f30cf9ed237308b856624b381ff8ffca8e77d126c5df422b5c435 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf | 2026-12-23 16:36:11 | d6bf823b015b259657835cef4c196c20651fe8345531c59451abc039636e81c9 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf | 2026-12-23 16:36:10 | 0ce9923af888bba3fb1ea60680a2d7c1e674c838fb0aea93cff4d052af7e3923 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf | 2026-12-23 16:36:11 | d6bf823b015b259657835cef4c196c20651fe8345531c59451abc039636e81c9 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf | 2026-12-23 16:36:10 | 0ce9923af888bba3fb1ea60680a2d7c1e674c838fb0aea93cff4d052af7e3923 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf | 2026-12-23 17:10:01 | a30f00dfc051808305ef54e8ec92f5210d8b985dbdc16c090817f652c2ed6509 | Merged |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf | 2026-12-23 17:10:00 | 58c5a3800819dd9015caaa89f932ab14f42e8d44c04680e1b60bb220a967665b | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf | 2026-12-23 17:10:01 | a30f00dfc051808305ef54e8ec92f5210d8b985dbdc16c090817f652c2ed6509 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf | 2026-12-23 17:10:00 | 58c5a3800819dd9015caaa89f932ab14f42e8d44c04680e1b60bb220a967665b | Excluded-duplicate |
| unknown | AVX512-Studio/HANDOFF_V39_SESSION.md | 2026-12-23 17:19:57 | 512a28e8eef17ce0e958e5a515e4ff7da3397d5b92c79b25b9b4e64b1538e865 | Merged |
| GPT | SlabLLM/docs/open-research/COVER_LETTER_RESEARCH_LABS_EN.md | 2026-12-23 17:21:13 | 093f04dc6c8b992f04a03cda805c8f404f3f4b180e43e7c80326f60574e6a724 | Merged |
| GPT | SlabLLM/docs/open-research/COVER_LETTER_RESEARCH_LABS_FR.md | 2026-12-23 17:21:15 | a83a69b3706ec019ece8605e315495c8ca822631722d9b42839eb3d8b931c911 | Excluded-duplicate |
| GPT | SlabLLM/docs/open-research/INDEX.md | 2026-12-23 17:21:16 | b674d04553ecae5b07dc5c31c85240f5f12efb42a479b4c0150c327e4b4c5ab0 | Merged |
| GPT | SlabLLM/docs/open-research/LIMITATIONS_AND_REPRODUCIBILITY.md | 2026-12-23 17:21:19 | 3af88f247f90e4f6c958825ed4cee136dd9667a0c684ea549273e63e1f911b44 | Merged |
| GPT | SlabLLM/docs/open-research/METHODOLOGY.md | 2026-12-23 17:21:22 | 7dbd4c596c6747068621488119b47b535910d653715031a7b1542d52cb0ba004 | Merged |
| GPT | SlabLLM/docs/open-research/README_LINK_SNIPPET.md | 2026-12-23 17:21:23 | 459ea31e4d270ab727714e16526ff8791cc46124773cbf9339a242daf3fc02e8 | Excluded-non-report |
| GPT | SlabLLM/docs/open-research/RESEARCH_PROJECTIONS_AND_APPLICATIONS.md | 2026-12-23 17:21:25 | b1760a1e2fa2097d8f8cbbbd294d7328dfb548d3183a65a716ac7820d82ca1a3 | Merged |
| GPT | SlabLLM/docs/open-research/TOOLS_MODELS_AND_PROMPTS.md | 2026-12-23 17:21:27 | 13c7fe3c75718f3d0ae65e9c03c458272009c23468836717d4dbdb671e2b5551 | Merged |
| GPT | SlabLLM/docs/open-research/CRITICAL_AUDIT_AND_CONSISTENCY.md | 2026-12-23 17:21:30 | 3df17af77126483c084f3ee4cbb64b553ac26dff7e96a0ee8f5deefab090d997 | Merged |
| unknown | SlabLLM/README.fr.md | 2026-12-23 17:58:25 | 3d415e826152c156284a50dbd3b7ec7d57d233e97e9992c9044612d803eb8305 | Excluded-duplicate |
| unknown | MlkBlk-IT-Profile/SVG_REVIEW_LOCAL.md | 2026-12-23 17:59:16 | 9dee5dce7bcb04a716b840a173b70fb6215459661fa4c02fa465b0886a0277f6 | Excluded-non-report |
| unknown | MlkBlk-IT-Profile/README.fr.md | 2026-12-23 18:16:09 | e42a0c9ab83b606c04f410a1258e94d625c65a7bd8406b6507d41e77c0d6ebed | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.md | 2026-12-23 22:29:23 | b5edd1f6a3da9afc75e2ae1c069024dd254bbe104ebae4d9a302e15120c56d3c | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.md | 2026-12-23 22:29:23 | b5edd1f6a3da9afc75e2ae1c069024dd254bbe104ebae4d9a302e15120c56d3c | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.md | 2026-12-23 22:29:29 | 710a91bf5c63c83a8d5bc5367e4a4e01881c368a35aa92d5b176035b9a8701ce | Excluded-duplicate |
| unknown | AVX512-Studio/PROGRESS_LOG_V35.md | 2026-12-23 22:29:38 | 9c5ba443ef96b93d93fe5db8247fe8e2209680af699faae90ac63059a1afe19f | Merged |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-23.md | 2026-12-23 23:49:45 | 4b337cc4329d05b917d5b42760c4f9e0845aae041814809aa3417cf09f519565 | Merged |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.md | 2026-12-24 00:45:52 | 2a4e336e0cb7096276aa02d38ef4c6b34ba7272a3746830fa2e7f732df4cd6cc | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.md | 2026-12-24 00:45:52 | 2a4e336e0cb7096276aa02d38ef4c6b34ba7272a3746830fa2e7f732df4cd6cc | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.pdf | 2026-12-24 00:45:52 | 3dabd34dc167d9ab0f7b7ec47853dc34b8445e4976f542aee00086a333fa289a | Excluded-duplicate |
| unknown | AVX512-Studio/CHANGELOG.md | 2026-12-24 01:06:30 | b062172c39fed093cb3a8f24b46065ced35cc85beb12c02f33111d5078d3d91a | Merged |
| unknown | AVX512-Studio/README.md | 2026-12-24 01:06:30 | df5bbdef904a8f30a63a4e0fea650353a90635774067f521380b7bf6397df1b3 | Merged |
| unknown | SlabLLM/README.md | 2026-12-24 01:23:58 | 20c26018182d53f7d17df76ca9a9def798a2996d5bdde86f2d49f6f2093ded47 | Merged |
| unknown | SlabLLM/CHANGELOG.md | 2026-12-24 01:23:58 | e46b293c1513951d11e38ec2fcfb60ef4f448a281b70df22b4f49053749aec63 | Merged |
| unknown | Unified-Memory-MCP/README.md | 2026-12-24 01:45:12 | d78372c53709c71e448aca5a686361ab055d353c43e4d9bccb531d0630797919 | Merged |
| unknown | Unified-Memory-MCP/README.fr.md | 2026-12-24 01:46:15 | 68b84833dd79d61507c04cf2e48c2d598fa381d7aa02466b530c17df7d2b6308 | Excluded-duplicate |
| unknown | Smart-MCP-Router/CHANGELOG.md | 2026-12-24 01:46:31 | 4fdd068232626ac3779b091ffa1c03e4dbf67cf91208b57c423b7a5d10cd4f96 | Merged |
| unknown | Smart-MCP-Router/README.fr.md | 2026-12-24 01:46:31 | a90db5a0f507619b05d56ed5b163b2d78b923eae379f19200e4479d50cfcf6e0 | Excluded-duplicate |
| unknown | Smart-MCP-Router/README.md | 2026-12-24 01:46:31 | 77783605e88bb12e382d6a09e6a5ce7acb29b9902208de96e6d7f435217ab267 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/README.md | 2026-12-24 02:14:22 | e221cdb8cc836c10fecc5032b0aa05ebc5c5167cb7aa51f3b29c7fd49c0a4720 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/CHANGELOG.md | 2026-12-24 02:14:22 | 0e32065df25514d44adedd7b4818cbb23e23f2d58cabc9a39e3250c693133eff | Excluded-duplicate |
| unknown | MlkBlk-IT-Profile/README.md | 2026-12-24 02:15:03 | 96de7ca4734910fb0a8b18c4ed29510934c3a877fad4df461ada17bbe3787421 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/README.fr.md | 2026-12-24 02:15:43 | ca4b12a9ae25a66fcce18352b84cf169638863dcfc5966bd33f783fb08d6f234 | Excluded-duplicate |
| unknown | SlabLLM/docs/papers/SLABLLM_V41_HARDWARE_AWARE_MOE_STREAMING_2026-12-24.md | 2026-12-24 03:36:56 | bc6b3e0e29127e2e342aef582345f9d51604e4c6cb0ace3a55032986ab25692f | Merged |
| unknown | SlabLLM/docs/papers/SLABLLM_V41_HARDWARE_AWARE_MOE_STREAMING_2026-12-24.pdf | 2026-12-24 03:38:17 | 004d802f943271df20be71fe2c0cdb0c3a445cb3af1301bb2bdf06b287e2c403 | Excluded-duplicate |
| unknown | SlabLLM/docs/papers/SLABLLM_PLATFORM360_MASTER_DOSSIER_2026-12-24.md | 2026-12-24 03:43:34 | c54e8e612b356897a29697678a29baa43866bcc88ec586cea8bbb61850caeff3 | Excluded-non-report |
| unknown | SlabLLM/docs/papers/SLABLLM_PLATFORM360_MASTER_DOSSIER_2026-12-24.pdf | 2026-12-24 03:43:38 | 70e9af60a90576ac35f538848de4daae5019a17d85f06aab037af6debf14f92f | Excluded-non-report |

## 12. License and Reproducibility Statement

SlabLLM code is released under the MIT license, as declared in the v3.9 technical report. This monograph text is released under Creative Commons Attribution 4.0 International (CC BY 4.0). llama.cpp / ggml remain under their own MIT license. Model weights keep their original licenses.

Reproducibility checklist:

- Record host, CPU, RAM capacity and speed, storage, GPU presence, and OS.
- Record model filename, quantization, size, and split hashes.
- Record cold load, TTFT, prompt rate, generation rate, hit rate, sampled peak RAM, and working set.
- Record repack time and raw-compute count.
- Separate raw MB/s from completion latency.
- Log available memory, standby size, modified pages, and Pages Input/s.
- Keep failed runs, including the December 23 177B abort.
- Do not convert a watchdog stop into a zero token rate.
- Publish SHA-256 of reports and of the engine binary used.
- Independent reproduction on a second machine remains outstanding.
