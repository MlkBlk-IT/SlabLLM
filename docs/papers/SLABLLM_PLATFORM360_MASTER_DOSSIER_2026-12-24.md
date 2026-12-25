# SlabLLM Platform 360° Master Technical Dossier and Specification

**Author:** Malik Belkacemi (MlkBlk-IT), Montreal, Canada  
**Date:** December 24, 2026  
**Document class:** Unified technical dossier  
**Integrity rule:** MEASURED means a figure was read from a 24-hour source or from a local artifact checked for this dossier. DESIGN and MODELED items are labeled. Unconfirmed claims are marked NON VÉRIFIÉ.

## Table of Contents

1. Executive Summary
2. Part 1 — Complete 24 h Scattered Source Inventory
3. Part 2 — Platform 360° Unified Architecture and Ecosystem Status
4. Part 3 — Empirically Verified Benchmarks and Telemetry (MEASURED)
5. Part 4 — SlabLLM v4.1 Closed-Loop Engine and Universal Auto-Tuner (DESIGN)
6. Part 5 — Hardware-Normalized Landscape and Amdahl-Bounded Projections (MODELED)
7. Part 6 — Master Validation Roadmap and Reproducibility Checklist

## Executive Summary

A scan of allowed D: workspaces found **57** markdown and PDF files created or modified since 2026-12-23 03:45 local time. The scan excluded llama.cpp, the model store, ISO trees, dependency and build directories, and timestamped backups. No LoFT or LOFT_micro markdown or PDF fell inside the 24-hour window.

The measured record now combines four layers. The December 23 v3.9 battery and desktop comparisons show SlabStudio generating on Flint-40B and NemoChonk-95B on a Dell Latitude 5420 with 31.39 GiB RAM and no discrete GPU. The December 23 177B attempt aborted during load at 95.97% RAM. The December 24 official 177B series completed 5/5 runs at 1.31–1.42 t/s with peak sampled RAM at most 74.97%. A four-handle NVMe probe raised raw throughput from 1,258 to 2,630 MB/s. Live telemetry recorded a 630× USB write-latency cliff.

SlabStudio v6.4.0 is named in the December 24 README and changelog. The portable SHA256SUMS file contains 1,075 non-empty lines; this dossier counted those lines and did not re-hash every listed file. Smart-MCP-Router v3.4.0 is confirmed. The 98.6% schema-savings figure and the 172=172 Qdrant figure appear in the profile README and were not independently reproduced here. SlabLLM v4.1 remains a design. Modeled token rates are not measurements.

## Part 1 — Complete 24 h Scattered Source Inventory

Window start: 2026-12-23 03:45. Timestamp is last-write local time. Origin is inferred only when a source states the producing agent; otherwise it is unknown. Paths are workspace-relative.

| Origin | Path | Timestamp | Bytes | SHA-256 | Status |
| --- | --- | --- | --- | --- | --- |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.6-step4_EN.pdf | 2026-12-23 05:51:40 | 2036053 | 4be1393a6820a6d17b2a78d68af1652d00c31b47c81d92ac3ef0b69a84e2b96f | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.6-step4_FR.pdf | 2026-12-23 05:51:40 | 2035760 | e3a5a0ed52f69308b5652d38b69aaa92b1e9768a97292febf1359ed771d50637 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/backup_v36_step4/SlabLLM_Technical_Report_v3.6-step4_EN.pdf | 2026-12-23 05:51:40 | 2036053 | 4be1393a6820a6d17b2a78d68af1652d00c31b47c81d92ac3ef0b69a84e2b96f | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/backup_v36_step4/SlabLLM_Technical_Report_v3.6-step4_FR.pdf | 2026-12-23 05:51:40 | 2035760 | e3a5a0ed52f69308b5652d38b69aaa92b1e9768a97292febf1359ed771d50637 | Excluded-duplicate |
| unknown | AVX512-Studio/benchmarks/v39/WAKEUP_REPORT_V39.md | 2026-12-23 13:10:10 | 8311 | 2e9e28296696f851b41a26aaf2fa3e2c0c202035df5d253defe6c71dd7a360d2 | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf | 2026-12-23 13:33:04 | 2168857 | 3c267c3256dd78d7947c4d6d096fccc2ad63c6f8d28eee70dea895c1503cdaf7 | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf | 2026-12-23 13:33:04 | 2169375 | f9c88efbbb25c5a34932f3a88c21116f6fa8c23d12d9cf6f0b70e269a6621ae3 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf | 2026-12-23 13:33:04 | 2168857 | 3c267c3256dd78d7947c4d6d096fccc2ad63c6f8d28eee70dea895c1503cdaf7 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf | 2026-12-23 13:33:04 | 2169375 | f9c88efbbb25c5a34932f3a88c21116f6fa8c23d12d9cf6f0b70e269a6621ae3 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.md | 2026-12-23 16:22:02 | 13342 | 862036498a68f6105d0ee0bf225478c076c2cde0a5c8d2096e0c3fbdc1cf77a9 | Merged |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.md | 2026-12-23 16:21:48 | 14615 | f10224a76a8f30cf9ed237308b856624b381ff8ffca8e77d126c5df422b5c435 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf | 2026-12-23 16:36:11 | 144286 | d6bf823b015b259657835cef4c196c20651fe8345531c59451abc039636e81c9 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf | 2026-12-23 16:36:10 | 145298 | 0ce9923af888bba3fb1ea60680a2d7c1e674c838fb0aea93cff4d052af7e3923 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf | 2026-12-23 16:36:11 | 144286 | d6bf823b015b259657835cef4c196c20651fe8345531c59451abc039636e81c9 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf | 2026-12-23 16:36:10 | 145298 | 0ce9923af888bba3fb1ea60680a2d7c1e674c838fb0aea93cff4d052af7e3923 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf | 2026-12-23 17:10:01 | 125590 | a30f00dfc051808305ef54e8ec92f5210d8b985dbdc16c090817f652c2ed6509 | Merged |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf | 2026-12-23 17:10:00 | 125798 | 58c5a3800819dd9015caaa89f932ab14f42e8d44c04680e1b60bb220a967665b | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf | 2026-12-23 17:10:01 | 125590 | a30f00dfc051808305ef54e8ec92f5210d8b985dbdc16c090817f652c2ed6509 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf | 2026-12-23 17:10:00 | 125798 | 58c5a3800819dd9015caaa89f932ab14f42e8d44c04680e1b60bb220a967665b | Excluded-duplicate |
| unknown | AVX512-Studio/HANDOFF_V39_SESSION.md | 2026-12-23 17:19:57 | 7281 | 512a28e8eef17ce0e958e5a515e4ff7da3397d5b92c79b25b9b4e64b1538e865 | Merged |
| GPT | SlabLLM/docs/open-research/COVER_LETTER_RESEARCH_LABS_EN.md | 2026-12-23 17:21:13 | 2929 | 093f04dc6c8b992f04a03cda805c8f404f3f4b180e43e7c80326f60574e6a724 | Merged |
| GPT | SlabLLM/docs/open-research/COVER_LETTER_RESEARCH_LABS_FR.md | 2026-12-23 17:21:15 | 3373 | a83a69b3706ec019ece8605e315495c8ca822631722d9b42839eb3d8b931c911 | Excluded-duplicate |
| GPT | SlabLLM/docs/open-research/INDEX.md | 2026-12-23 17:21:16 | 2178 | b674d04553ecae5b07dc5c31c85240f5f12efb42a479b4c0150c327e4b4c5ab0 | Merged |
| GPT | SlabLLM/docs/open-research/LIMITATIONS_AND_REPRODUCIBILITY.md | 2026-12-23 17:21:19 | 6516 | 3af88f247f90e4f6c958825ed4cee136dd9667a0c684ea549273e63e1f911b44 | Merged |
| GPT | SlabLLM/docs/open-research/METHODOLOGY.md | 2026-12-23 17:21:22 | 5573 | 7dbd4c596c6747068621488119b47b535910d653715031a7b1542d52cb0ba004 | Merged |
| GPT | SlabLLM/docs/open-research/README_LINK_SNIPPET.md | 2026-12-23 17:21:23 | 1499 | 459ea31e4d270ab727714e16526ff8791cc46124773cbf9339a242daf3fc02e8 | Excluded-non-report |
| GPT | SlabLLM/docs/open-research/RESEARCH_PROJECTIONS_AND_APPLICATIONS.md | 2026-12-23 17:21:25 | 3633 | b1760a1e2fa2097d8f8cbbbd294d7328dfb548d3183a65a716ac7820d82ca1a3 | Merged |
| GPT | SlabLLM/docs/open-research/TOOLS_MODELS_AND_PROMPTS.md | 2026-12-23 17:21:27 | 4226 | 13c7fe3c75718f3d0ae65e9c03c458272009c23468836717d4dbdb671e2b5551 | Merged |
| GPT | SlabLLM/docs/open-research/CRITICAL_AUDIT_AND_CONSISTENCY.md | 2026-12-23 17:21:30 | 7410 | 3df17af77126483c084f3ee4cbb64b553ac26dff7e96a0ee8f5deefab090d997 | Merged |
| unknown | SlabLLM/README.fr.md | 2026-12-23 17:58:25 | 14830 | 3d415e826152c156284a50dbd3b7ec7d57d233e97e9992c9044612d803eb8305 | Excluded-duplicate |
| unknown | MlkBlk-IT-Profile/SVG_REVIEW_LOCAL.md | 2026-12-23 17:59:16 | 18566 | 9dee5dce7bcb04a716b840a173b70fb6215459661fa4c02fa465b0886a0277f6 | Excluded-non-report |
| unknown | MlkBlk-IT-Profile/README.fr.md | 2026-12-23 18:16:09 | 38194 | e42a0c9ab83b606c04f410a1258e94d625c65a7bd8406b6507d41e77c0d6ebed | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.md | 2026-12-23 22:29:23 | 6059 | b5edd1f6a3da9afc75e2ae1c069024dd254bbe104ebae4d9a302e15120c56d3c | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.md | 2026-12-23 22:29:23 | 6059 | b5edd1f6a3da9afc75e2ae1c069024dd254bbe104ebae4d9a302e15120c56d3c | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.md | 2026-12-23 22:29:29 | 6367 | 710a91bf5c63c83a8d5bc5367e4a4e01881c368a35aa92d5b176035b9a8701ce | Excluded-duplicate |
| unknown | AVX512-Studio/PROGRESS_LOG_V35.md | 2026-12-23 22:29:38 | 45228 | 9c5ba443ef96b93d93fe5db8247fe8e2209680af699faae90ac63059a1afe19f | Merged |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-23.md | 2026-12-23 23:49:45 | 3256 | 4b337cc4329d05b917d5b42760c4f9e0845aae041814809aa3417cf09f519565 | Merged |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.md | 2026-12-24 00:45:52 | 2763 | 2a4e336e0cb7096276aa02d38ef4c6b34ba7272a3746830fa2e7f732df4cd6cc | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.md | 2026-12-24 00:45:52 | 2763 | 2a4e336e0cb7096276aa02d38ef4c6b34ba7272a3746830fa2e7f732df4cd6cc | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.pdf | 2026-12-24 00:45:52 | 4781 | 3dabd34dc167d9ab0f7b7ec47853dc34b8445e4976f542aee00086a333fa289a | Excluded-duplicate |
| unknown | AVX512-Studio/CHANGELOG.md | 2026-12-24 01:06:30 | 4480 | b062172c39fed093cb3a8f24b46065ced35cc85beb12c02f33111d5078d3d91a | Merged |
| unknown | AVX512-Studio/README.md | 2026-12-24 01:06:30 | 9865 | df5bbdef904a8f30a63a4e0fea650353a90635774067f521380b7bf6397df1b3 | Merged |
| unknown | SlabLLM/README.md | 2026-12-24 01:23:58 | 21362 | 20c26018182d53f7d17df76ca9a9def798a2996d5bdde86f2d49f6f2093ded47 | Merged |
| unknown | SlabLLM/CHANGELOG.md | 2026-12-24 01:23:58 | 6443 | e46b293c1513951d11e38ec2fcfb60ef4f448a281b70df22b4f49053749aec63 | Merged |
| unknown | Unified-Memory-MCP/README.md | 2026-12-24 01:45:12 | 7104 | d78372c53709c71e448aca5a686361ab055d353c43e4d9bccb531d0630797919 | Merged |
| unknown | Unified-Memory-MCP/README.fr.md | 2026-12-24 01:46:15 | 2918 | 68b84833dd79d61507c04cf2e48c2d598fa381d7aa02466b530c17df7d2b6308 | Excluded-duplicate |
| unknown | Smart-MCP-Router/CHANGELOG.md | 2026-12-24 01:46:31 | 4582 | 4fdd068232626ac3779b091ffa1c03e4dbf67cf91208b57c423b7a5d10cd4f96 | Merged |
| unknown | Smart-MCP-Router/README.fr.md | 2026-12-24 01:46:31 | 3469 | a90db5a0f507619b05d56ed5b163b2d78b923eae379f19200e4479d50cfcf6e0 | Excluded-duplicate |
| unknown | Smart-MCP-Router/README.md | 2026-12-24 01:46:31 | 14053 | 77783605e88bb12e382d6a09e6a5ce7acb29b9902208de96e6d7f435217ab267 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/README.md | 2026-12-24 02:14:22 | 10807 | e221cdb8cc836c10fecc5032b0aa05ebc5c5167cb7aa51f3b29c7fd49c0a4720 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/CHANGELOG.md | 2026-12-24 02:14:22 | 4799 | 0e32065df25514d44adedd7b4818cbb23e23f2d58cabc9a39e3250c693133eff | Excluded-duplicate |
| unknown | MlkBlk-IT-Profile/README.md | 2026-12-24 02:15:03 | 39195 | 96de7ca4734910fb0a8b18c4ed29510934c3a877fad4df461ada17bbe3787421 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/README.fr.md | 2026-12-24 02:15:43 | 11918 | ca4b12a9ae25a66fcce18352b84cf169638863dcfc5966bd33f783fb08d6f234 | Excluded-duplicate |
| unknown | SlabLLM/docs/papers/SLABLLM_V41_HARDWARE_AWARE_MOE_STREAMING_2026-12-24.md | 2026-12-24 03:36:56 | 15945 | bc6b3e0e29127e2e342aef582345f9d51604e4c6cb0ace3a55032986ab25692f | Merged |
| unknown | SlabLLM/docs/papers/SLABLLM_V41_HARDWARE_AWARE_MOE_STREAMING_2026-12-24.pdf | 2026-12-24 03:38:17 | 22027 | 004d802f943271df20be71fe2c0cdb0c3a445cb3af1301bb2bdf06b287e2c403 | Excluded-duplicate |
| unknown | SlabLLM/docs/papers/SLABLLM_PLATFORM360_MASTER_DOSSIER_2026-12-24.md | 2026-12-24 03:43:34 | 20035 | c54e8e612b356897a29697678a29baa43866bcc88ec586cea8bbb61850caeff3 | Excluded-non-report |
| unknown | SlabLLM/docs/papers/SLABLLM_PLATFORM360_MASTER_DOSSIER_2026-12-24.pdf | 2026-12-24 03:43:38 | 26072 | 70e9af60a90576ac35f538848de4daae5019a17d85f06aab037af6debf14f92f | Excluded-non-report |

The two master-dossier rows are the pre-rewrite outputs discovered by the scan. They are listed so the inventory is complete. This document replaces them.

## Part 2 — Platform 360° Unified Architecture and Ecosystem Status

### 2.1 Mission

The public contract across the v3.9 report, the open-research pack, SlabStudio README, and the v4.1 paper is: run large MoE models on CPU-only commodity laptops, keep a $0 project budget, keep sampled RAM near a 75% cap where the protocol requires it, open GGUF weights read-only, and publish code under MIT with report text under CC BY 4.0.

The 177B megatest states that physical NVMe write delta was not measured. Zero NVMe weight writes remains a design requirement and a read-only open, not a completed hardware write-counter proof for the 177B series.

### 2.2 Component status

| Component | Status recorded in 24 h sources | Verification note |
| --- | --- | --- |
| SlabLLM v3.9 | Engine used for the December 23 battery | Server SHA-256 CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5 |
| SlabLLM v4.0 | Named as the December 24 engine in SlabLLM changelog and public SlabStudio README | 177B five-run series is the measured v4.0 baseline |
| SlabStudio v6.4.0 | Named in AVX512-Studio README, changelog, and public README | Local AVX512-Studio README badge still says engine v3.9; public README badge says engine v4.0 |
| Smart-MCP-Router v3.4.0 | README and changelog dated 2026-12-24 | Dashboard documented on loopback 8788 |
| Unified-Memory-MCP | README modified 2026-12-24 | README records 101/101 Qdrant sync |
| LoFT / LOFT_micro | No markdown or PDF modified in the 24 h window | No 24 h LoFT metric merged |

### 2.3 Loopback contracts

No live port probe was performed for this dossier.

| Port | Role | Evidence |
| --- | --- | --- |
| 1235 | SlabStudio / SlabLLM inference | Comparison cleanup notes; SlabStudio README |
| 8767 | Unified-Memory MCP | Unified-Memory protocol and SlabLLM README |
| 8788 | Smart-MCP-Router dashboard and default port | Smart-MCP-Router README and servers.json |
| 8787 | Optional hub delegate; disabled in servers.json | servers.json hubDelegate |
| 16333 | Qdrant | Smart-MCP-Router catalog and servers.json |
| 20128 | OmniRoute MCP stream | Smart-MCP-Router catalog and servers.json |

### 2.4 Interface grammar

SlabStudio README documents Obsidian Optics with Simple/Pro mode. Smart-MCP-Router 3.4.0 documents a Simple/Pro dashboard. The profile README applies the Obsidian Optics label to Smart-MCP-Router; the Smart-MCP-Router README itself says Simple/Pro and does not use that label.

### 2.5 Ecosystem figures checked for this dossier

| Claim | Check performed | Status |
| --- | --- | --- |
| Portable SHA256SUMS has 1,075 entries | Counted 1,075 non-empty lines in the portable manifest | Line count MEASURED; per-file re-hash not rerun |
| Smart-MCP-Router 98.6% schema savings | Profile README calls it a catalog estimate. Local catalog schemaBytes sum is 2,513,517 across 1,546 tools. The 98.6% figure was not recomputed from the live router formula | NON VÉRIFIÉ |
| Unified-Memory 172=172 | Profile README states 172=172 at check time. Unified-Memory README states 101/101 | NON VÉRIFIÉ; sources conflict |
| Smart-MCP-Router 20/20 tests | French README states 9/9. Changelog records other suite counts, not 20/20 | NON VÉRIFIÉ |

### 2.6 Hardware note

The v3.9 technical report states 31.39 GiB DDR4-3200. The v4.1 paper states DDR4-2667. The 177B megatest states 31.39 GiB and does not state memory speed. Capacity is shared; speed remains unresolved.

## Part 3 — Empirically Verified Benchmarks and Telemetry (MEASURED)

### 3.1 v3.6-step4 historical cover figures

The v3.6-step4 English report cover records Flint 40B preview load 10.2× faster at an 80% cap, 7.6× at 75%, peak RAM from 99% to 66%, max logprob delta 0.000000 on the cited cache comparison, and GGUF opened read-only. These are historical cover figures, later superseded by the v3.9 report.

### 3.2 v3.9 battery

Protocol: temperature 0, top_k 1, seed 42, 64 tokens, CPU only, Latitude 5420. Wakeup report peak RAM maximum 73.0%. Handoff records battery peak 72.87% on Nemotron long.

| Model / run | tg t/s | RAM % | Hit % |
| --- | --- | --- | --- |
| Flint short | 8.879 | 71.7 | 68.0 |
| Flint long kept repeat | 7.250 | 72.2 | 66.1 |
| Flint long battery anomaly | 3.532 | — | — |
| Qwen4 short | 4.770 | 54.8 | 82.3 |
| Qwen4 long | 4.578 | 69.9 | 94.5 |
| NemoChonk short | 3.221 | 72.0 | 57.7 |
| NemoChonk 128 | 3.203 | 72.2 | 57.5 |
| Qwen3-Coder short | 13.086 | 62.2 | 90.3 |
| Qwen3-Coder long | 6.174 | 72.1 | 92.5 |
| Nemotron short | 6.428 | 71.7 | 74.8 |
| Nemotron long | 6.002 | 72.9 | 68.8 |
| LFM2.5 short | 23.663 | 43.7 | 92.9 |
| LFM2.5 long | 20.591 | 44.4 | 99.6 |
| Qwen3.5-9B dense short | 5.704 | 47.0 | — |
| Qwen3.5-9B dense long | 5.343 | 47.5 | — |

Raw-kernel unit test: 32,160 comparisons per tested type, 0 differences. Q4_K raw kernel is slower in cache than the repacked path (48.2 vs 62.2 G weights/s on the cited microtest). Flint long 3.532 t/s remains an unexplained I/O anomaly.

### 3.3 Four-engine desktop comparison

| Engine | LFM2.5 medium tg | Flint-40B | NemoChonk-95B |
| --- | --- | --- | --- |
| SlabStudio v3.9 | 25.215 t/s | 4.699 t/s, RAM 71.64% | 3.044 t/s, RAM 71.57% |
| LM Studio 0.4.32.0 | 20.075 t/s, client estimate | Watchdog at 99.67% RAM | Refused, insufficient resources |
| Jan 0.8.8 | 22.582 t/s | Architecture unknown | Architecture unknown |
| Unsloth Desktop 0.1.940-beta | 21.643 t/s | Watchdog, peak 99.08% | Watchdog, peak 98.23% |

One pass per cell. LM Studio used AVX2. A stop is not a zero token rate.

### 3.4 December 23 177B abort

Watchdog warning at 81.83% RAM and hard abort at 95.97% RAM during load. No generation table.

### 3.5 December 24 official 177B series

Model: Qwen3.8-Flash-Next, about 177B, UD-Q4_K_XL, 103.68 GiB. Cold load 8.26 s. Series predates four-handle pooling.

| Run | TTFT ms | pp t/s | tg t/s | RAM % | WS GiB | Hit % | NVMe MB/s | Repack ms | Raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 29,794 | 2.32 | 1.35 | 74.97 | 11.99 | 46.10 | 1,120.63 | 0.00 | 0 |
| 2 | 14,113 | 2.35 | 1.35 | 74.95 | 12.05 | 52.31 | 1,120.35 | 0.00 | 0 |
| 3 | 14,921 | 2.84 | 1.33 | 74.71 | 12.43 | 52.10 | 1,112.27 | 0.00 | 0 |
| 4 | 15,255 | 2.90 | 1.42 | 74.09 | 12.69 | 57.23 | 1,102.89 | 0.00 | 0 |
| 5 | 14,193 | 2.28 | 1.31 | 74.87 | 12.70 | 51.86 | 1,099.82 | 0.00 | 0 |

Ranges: pp 2.28–2.90 t/s; tg 1.31–1.42 t/s; hit 46.10%–57.23%; peak sampled RAM ≤ 74.97%; working set 11.99–12.70 GiB; repack 0; raw computes 0. Trim experiment rolled back at 75.26% RAM.

### 3.6 Four-handle NVMe discovery

Public SlabStudio README and the v4.1 paper record a one-second probe: 1,258 MB/s with one handle and 2,630 MB/s with four handles, +109%. IoRing remains opt-in. This is raw throughput, not token rate. A clean 177B token-rate rerun after pooling is pending.

### 3.7 Live multi-bus telemetry

Recorded in the v4.1 paper. Window: 30 samples over 58.48 s under concurrent download and external copy.

| Counter | Value |
| --- | --- |
| CPU average / peak | 15.60% / 29.50% |
| DPC + interrupt | 0.84% + 0.62% |
| Standby Normal | 16.53 GiB |
| Modified pages | 102 MiB average / 242 MiB peak |
| Pages Input/s | 4,681 average / 12,070 peak |
| NVMe read / write latency | 0.315 ms / 0.116 ms |
| USB read latency | 2.804 ms |
| USB write latency | 72.97 ms average / 88.06 ms p95 |

72.97 ms against 0.116 ms is the 630× write-latency cliff. C: and D: share one NVMe controller.

### 3.8 Unified-Memory figures recorded in its README

| Metric | Recorded value |
| --- | --- |
| Hybrid recall p50 / p95 | 1.18–1.21 ms / 7.82–9.94 ms |
| Idle RSS, ONNX unloaded | 48.6–54.1 MB |
| Live synced bus | 101/101 |
| Isolated unit tests | 4/4 core suites PASS |

## Part 4 — SlabLLM v4.1 Closed-Loop Engine and Universal Auto-Tuner

**Status: DESIGN / IN-PROGRESS VALIDATION.**

- Elastic standby-aware RAM controller: no standby double-counting, no operating-system cache purge, reserve max(512 MiB, 5% of RAM), yield when Pages Input/s exceeds 2,000.
- Closed-loop QPC p50/p95 latency controller and 32 × 4 KiB boot micro-probe. Tiers: below 1.5 ms, 1.5–10 ms, above 10 ms. C: and D: treated as one controller.
- CPU compute and PCIe DMA overlap, N+1 route-predicted prefetch, DeepSeek-V4.1-Flash 763B lazy Engram window.
- Companion SlabStudio hardware_probe and tuning_policy for 4–32+ GiB hosts. Specified, not benchmarked in the 24 h corpus.

## Part 5 — Hardware-Normalized Landscape and Amdahl-Bounded Projections

**Status: MODELED.**

| Context named in the v4.1 paper | Hardware | Use |
| --- | --- | --- |
| colibri | Ryzen 8-core, DDR5, 64 GB | Context only |
| slotstream | Apple Silicon MLX | Different ISA |
| neutron42-jp | Linux Ryzen AI 9 | Different OS and CPU |
| Unsloth 64 GB baseline | 64 GB class host | Larger RAM than 31.39 GiB |

| Model | Class | Envelope |
| --- | --- | --- |
| Qwen 177B | Measured v4.0 baseline | 1.31–1.42 t/s |
| Qwen 177B | Modeled v4.0+v4.1 target | 1.90–2.35 t/s |
| Qwen 177B | Modeled ceiling on this 4-core host | ~2.40–2.65 t/s |
| DeepSeek 763B, 335 GB | Modeled first-boot target | 0.45–0.85 t/s |

## Part 6 — Master Validation Roadmap and Reproducibility Checklist

1. After the current download finishes and the model volume is idle, run a clean 177B benchmark with four-handle reads and v4.1 controls.
2. Boot DeepSeek-V4.1-Flash 763B on an idle disk and record cold load, token rate, hit rate, peak RAM, and Engram traffic.
3. A/B the elastic RAM controller against the retired static cap.
4. Measure physical NVMe write delta before generalizing a zero-write claim.
5. Resolve the DDR4-3200 versus DDR4-2667 conflict.
6. Re-hash the 1,075 portable manifest entries, recompute the router savings formula, and reconcile 101/101 versus 172=172 before public restatement.
7. Keep failed runs, including the December 23 177B abort.
8. Separate server timings from client estimates, and never convert a watchdog stop into a zero token rate.
9. Publish SHA-256 of reports and of the engine binary used.
10. Independent reproduction on a second machine remains outstanding. Until the clean 177B rerun and the DeepSeek 763B first boot are measured, the December 24 five-run series remains the empirically supported 177B baseline.
