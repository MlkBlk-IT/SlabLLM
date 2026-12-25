# SlabLLM v4.0/v4.1: Hardware-Aware Mixture-of-Experts Streaming on Commodity CPU-Only Laptops

**Author:** Malik Belkacemi (MlkBlk-IT), Montreal, Canada  
**Date:** December 24, 2026  
**Document class:** Technical research paper  
**Integrity rule:** Sections 2–4 report empirically measured results. Section 5 is architectural design pending clean-benchmark validation. Section 6 is a modeled, Amdahl-bounded envelope and is not a measured result.

## Abstract

Frontier Mixture-of-Experts (MoE) models in the 177B–763B class exceed the resident memory of commodity and older laptops. SlabLLM addresses this constraint by streaming only the active expert weights from local storage, with a bounded RAM slab, zero GPU requirement, and a design target of zero NVMe weight writes during inference. On a Dell Latitude 5420 with 31.39 GiB DDR4-2667, an Intel Core i7-1185G7, and no discrete GPU, Qwen3.8-Flash-Next (~177B, UD-Q4_K_XL, 103.68 GiB) completed a five-run CPU-only benchmark: cold load 8.26 s, prompt processing 2.28–2.90 t/s, token generation 1.31–1.42 t/s, expert hit rate 46.10%–57.23%, and peak sampled RAM at most 74.97%. A subsequent Windows I/O study showed that a single direct-read handle serialized NVMe traffic near 1,100–1,258 MB/s, while four-handle pooling raised measured raw throughput to 2,630 MB/s (+109%). Live telemetry under concurrent download and USB copy load found the CPU 84% idle on average, kernel I/O overhead below 1.5%, and a 630× completion-latency cliff between the internal NVMe and a saturated USB write path. Those measurements motivate SlabLLM v4.1: an elastic standby-aware RAM slab, a closed-loop p50/p95 latency I/O controller, and compute/DMA overlap with route-predicted prefetch. The v4.1 mechanisms are designed and awaiting a clean benchmark; they are not claimed as measured token-rate gains.

## 1. Motivation and Global Accessibility Thesis

Large MoE models concentrate capacity in sparsely activated experts. A 177B or 763B checkpoint can therefore be useful even when only a fraction of its weights participate in any one token. The practical barrier on a low-budget laptop is not arithmetic peak alone. It is the combination of limited DRAM, a shared storage controller, and an operating system that already holds a large standby cache.

The accessibility thesis of this work is deliberately narrow. A student, researcher, or independent developer with a 0-GPU laptop, including machines from the late 2000s through current 32 GiB systems, should be able to run frontier MoE inference from local storage without a paid accelerator and without rewriting model weights back to NVMe. The $0 budget constraint excludes cloud GPUs and paid inference APIs. The zero-write constraint excludes schemes that materialize a second full-precision or requantized copy of the checkpoint as a side effect of serving.

SlabLLM v4.0 already demonstrated that a 177B quantized MoE can generate tokens on the Latitude 5420 inside a sampled RAM envelope below 75%. The remaining gap is efficiency under real multitasking: idle CPU cycles, unused standby memory, and storage latency that changes by orders of magnitude when USB devices, downloads, or the shared OS/model NVMe controller are busy. Version 4.1 is the closed-loop response to that gap.

## 2. Experimental Platform and Measured 177B Baseline

**Status: EMPIRICALLY MEASURED.**

### 2.1 Platform

| Component | Specification |
| --- | --- |
| Host | Dell Latitude 5420 |
| CPU | Intel Core i7-1185G7, 4 cores / 8 threads, AVX-512 / VNNI |
| Memory | 31.39 GiB DDR4-2667 |
| Storage | Kingston NV3 1 TB NVMe, PCIe |
| GPU | None (CPU-only inference) |
| OS | Windows 11 Pro |

The official five-run baseline was collected before the four-handle NVMe read-pooling change. RAM peaks are 1-second samples and cannot exclude spikes between samples. Physical NVMe write delta was not measured in that report. NVMe bandwidth in the table is the engine’s cumulative statistic.

### 2.2 Model

Qwen3.8-Flash-Next, approximately 177B parameters (125B MoE + 51B n-gram), quantization UD-Q4_K_XL, file size 103.68 GiB, 512 experts with 10 active.

### 2.3 Five sequential runs

Cold load for the official series: **8.26 s**.

| Run | TTFT ms | pp t/s | tg t/s | RAM % | WS GiB | Hit % | NVMe MB/s | Repack ms | Raw computes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 29,794 | 2.32 | 1.35 | 74.97 | 11.99 | 46.10 | 1,120.63 | 0.00 | 0 |
| 2 | 14,113 | 2.35 | 1.35 | 74.95 | 12.05 | 52.31 | 1,120.35 | 0.00 | 0 |
| 3 | 14,921 | 2.84 | 1.33 | 74.71 | 12.43 | 52.10 | 1,112.27 | 0.00 | 0 |
| 4 | 15,255 | 2.90 | 1.42 | 74.09 | 12.69 | 57.23 | 1,102.89 | 0.00 | 0 |
| 5 | 14,193 | 2.28 | 1.31 | 74.87 | 12.70 | 51.86 | 1,099.82 | 0.00 | 0 |

Measured ranges across the five runs:

| Metric | Measured range |
| --- | --- |
| Prompt processing | 2.28–2.90 t/s |
| Token generation | 1.31–1.42 t/s |
| Expert hit rate | 46.10%–57.23% |
| Peak sampled RAM | ≤ 74.97% |
| Working set | 11.99–12.70 GiB |
| Repack time | 0.00 ms |
| Raw computes | 0 |
| Pre-4-handle NVMe bandwidth | 1,099.82–1,120.63 MB/s |

All five runs passed. A static trim-hysteresis experiment was rolled back after its watchdog sampled 75.26% RAM. That rollback is evidence that a fixed system-RAM percentage is brittle on this host: the same machine can sit near the cap because Windows reports standby pages as available or unavailable depending on concurrent pressure, while a one-point overshoot trips the guard.

## 3. Windows I/O Serialization Discovery

**Status: EMPIRICALLY MEASURED.**

A Defender exclusion alone left NVMe read throughput flat at 1,100–1,121 MB/s. The limiting factor was not antivirus scanning. It was single-handle Windows I/O serialization on the direct, unbuffered read path.

Four-handle direct-read pooling broke that serialization. Measured raw throughput rose from **1,258 MB/s to 2,630 MB/s**, a **+109%** increase. Four-handle pooling is now the wired default. IoRing remains opt-in. DeepSeek-V4.1-Flash 763B (335 GB; 552B MoE + 196B Engram) has lazy streaming and a loader guard wired; a first-boot token-rate measurement on an idle disk is still pending and is not reported here as a completed benchmark.

The 2,630 MB/s figure is a raw-read measurement, not a token-generation result. Token rate remains bounded by expert hit rate, DDR4-2667 bandwidth, and the four physical cores.

## 4. Live Multi-Bus Hardware Telemetry Under Concurrent Load

**Status: EMPIRICALLY MEASURED.** Capture window: 30 samples over 58.48 s, during a concurrent Hugging Face download and an external-drive copy.

### 4.1 CPU and kernel I/O

| Counter | Average | Peak |
| --- | --- | --- |
| CPU utilization | 15.60% | 29.50% |
| DPC time | 0.84% | — |
| Interrupt time | 0.62% | — |

Average CPU idle capacity was therefore about 84%. Combined DPC and interrupt time stayed below 1.5%, so kernel I/O overhead was not the dominant cost during the capture.

### 4.2 Memory

| Counter | Measured value |
| --- | --- |
| Available memory | 16,965–17,602 MiB |
| Standby Normal | 16.53 GiB |
| Standby Core | 75 MiB |
| Modified pages | 102 MiB average / 242 MiB peak |
| Pages Input/s | 4,681 average / 12,070 peak |

The operational rule taken from this capture is: do not force operating-system cache purges. Standby memory is reclaimable cache, not free anonymous RAM that an inference process may seize by emptying the list. The safer sensor is hard-page input. A rising Pages Input/s rate means the machine is already paying disk latency to satisfy memory demand.

### 4.3 Completion-latency cliff

| Path | Role during capture | Read or write latency | Throughput | Queue |
| --- | --- | --- | --- | --- |
| C: / D: Kingston NV3 | Shared OS and model controller | 0.315 ms read / 0.116 ms write | Read 1.77 MiB/s, write 17.67 MiB/s during the capture | 0.00 |
| G: USB UAS | External read path | 2.804 ms read | 16.49 MiB/s | 0.07 |
| F: USB UAS | SLC-saturated write path | 72.97 ms average / 88.06 ms p95 write | 16.51 MiB/s | 1.10 |
| Wi-Fi AX201 | Network receive | — | 13.72 MiB/s RX | — |

Relative to the NVMe read completion of 0.315 ms, the USB read path was about 9× slower, and the saturated USB write path was about 232× slower on the average and about 280× slower at p95. Using the reported 72.97 ms average against 0.116 ms NVMe write latency gives the 630× write-latency cliff cited in the experimental notes. Completion latency, not nominal interface generation, is the hardware-truth sensor.

### 4.4 Why static constants fail

During the same class of load, observed copy and download rates moved sharply: one download path fell from 130 MB/s to 13.9 MB/s, and one USB copy path fell from 32.3 MB/s to 17.8 MB/s after SLC-cache saturation. A static ETA, a static handle count, and a static RAM percentage cannot track that change. C: and D: also share one physical NVMe controller, so SlabLLM must watch aggregate controller contention rather than only its own threads.

## 5. SlabLLM v4.1 Closed-Loop Hardware-Aware Architecture

**Status: ARCHITECTURAL DESIGN AND IN-PROGRESS VALIDATION.** None of the token-rate effects in this section have a clean post-change benchmark yet. They are design targets.

### 5.1 Elastic standby-aware RAM slab

The v4.0 guard used a static system-RAM cap and a restore band three percentage points below that cap. The failed 75.26% trim sample showed that this hysteresis is too coarse.

The v4.1 design replaces that rule with an elastic slab:

1. Do not double-count Windows standby pages as process-owned free memory.
2. Never purge the operating-system cache to manufacture headroom.
3. Keep a reserve of `max(512 MiB, 5% of total RAM)`.
4. Grow the expert slab only while available memory remains above that reserve, modified pages stay modest, and Pages Input/s is not elevated.
5. Yield immediately when Pages Input/s exceeds 2,000, by parking cold unpinned slots rather than waiting for a static percentage trip.

This design is intended to reclaim idle standby capacity without converting cache pressure into an out-of-memory event.

### 5.2 Closed-loop latency I/O controller

Static handle and lookahead constants are replaced by live QueryPerformanceCounter feedback on read-completion latency.

| Boot or live p50/p95 class | Latency tier | Intended I/O posture |
| --- | --- | --- |
| Fast local NVMe | < 1.5 ms | Four-handle pooling, deeper queue |
| Contended NVMe or healthy USB | 1.5–10 ms | Reduced handles and lookahead |
| Saturated or slow USB | > 10 ms | Single handle, shallow queue, no aggressive prefetch |

A 32 × 4 KiB boot micro-probe classifies each model volume before the first token. C: and D: are treated as one controller. Cold expert and Engram streams continue to use `FILE_FLAG_NO_BUFFERING`. Hot LFU slabs remain pinned in the RAM arena. The controller’s job is to adapt when SLC caches empty, thermals rise, or background traffic appears on the shared NVMe.

### 5.3 Compute, DMA overlap, and N+1 prefetch

Telemetry showed idle CPU time while storage completions were outstanding. The v4.1 dispatch path is designed to return resident expert hits to compute immediately, while `refill_layer` issues asynchronous reads for misses on the remaining handles. After router top-k, an N+1 predictor may submit the next layer’s likely experts from the previous token’s route, scored by recency and frequency.

DeepSeek-V4.1-Flash 763B uses a lazy Engram window: only the active Engram slice is streamed, rather than pinning the 196B Engram set in RAM. Hit-rate improvement beyond the measured 46–57% band is a design objective, not a measured v4.1 result.

### 5.4 Companion universal auto-tuner

A companion auto-tuner is specified as SlabStudio `hardware_probe` plus `tuning_policy` for hosts from 4 GiB to 32 GiB and above. The probe records RAM size, storage latency tier, and CPU core count. The policy then selects slab reserve, handle count, and prefetch depth. This tuner is a design component of the v4.1 program and is not reported here as a shipped, benchmarked controller.

## 6. Hardware-Normalized Landscape and Modeled Performance Envelope

**Status: MODELED / AMDAHL-BOUNDED.** The figures in this section are not new measurements.

### 6.1 Context relative to other public efforts

| Effort | Hardware context | Relevance to this paper |
| --- | --- | --- |
| colibri | Ryzen 8-core, DDR5, 64 GB | Higher core count and memory bandwidth than the Latitude 5420 |
| slotstream | Apple Silicon, MLX only | Different ISA and unified-memory path; not a Windows NVMe baseline |
| neutron42-jp | Linux, Ryzen AI 9 | Linux I/O stack and a newer mobile CPU |
| Unsloth 64 GB baseline | 64 GB class host | Larger resident budget than 31.39 GiB |

These comparisons are contextual only. They are not re-measured on the Latitude 5420 in this paper.

### 6.2 Modeled targets

Amdahl’s law bounds any v4.1 gain by the fraction of token time still spent in expert misses, DDR4 traffic, and single-thread routing. On a 4-core DDR4-2667 host, the modeled envelope is:

| Model | Status of figure | Modeled token-generation target |
| --- | --- | --- |
| Qwen3.8-Flash-Next 177B | Modeled v4.0+v4.1 target | 1.90–2.35 t/s |
| Qwen3.8-Flash-Next 177B | Modeled ceiling on this CPU/RAM | ~2.40–2.65 t/s |
| DeepSeek-V4.1-Flash 763B (335 GB) | Modeled first-boot target | 0.45–0.85 t/s |

The measured v4.0 baseline remains 1.31–1.42 t/s. The modeled 177B range assumes higher hit rate, four-handle reads, and overlap; it is not a substitute for a clean rerun.

## 7. Limitations, Reproducibility, and Next Validation Milestones

### 7.1 Limitations

- The official 177B table is a five-run series on one laptop, one quantization, and one prompt family.
- RAM peaks are 1-second samples.
- Physical NVMe write delta was not measured in the official 177B report.
- The 2,630 MB/s result is raw I/O throughput, not tokens per second.
- Telemetry was captured under concurrent download and USB copy load, so it describes a busy machine rather than an idle decode-only run.
- v4.1 mechanisms are designed; they have not yet produced a clean token-rate table.
- DeepSeek 763B first-boot generation rate is not yet measured on an idle disk.
- Cross-engine comparisons in Section 6 are literature/context notes, not paired reruns.

### 7.2 Reproducibility notes

A reproduction should record host model, CPU, RAM size and speed, storage model, GPU presence, OS, model filename, quantization, file size, cold-load time, prompt and generation token rates, hit rate, sampled peak RAM, working set, repack time, and raw-compute count. Storage claims should separate raw MB/s from completion latency. Any RAM policy should log available memory, modified pages, standby size, and Pages Input/s rather than a single utilization percentage.

### 7.3 Next validation milestones

1. Clean Qwen3.8-Flash-Next 177B benchmark with four-handle reads and the v4.1 closed-loop controls, on an otherwise idle host.
2. DeepSeek-V4.1-Flash 763B first boot after the model volume is idle, reporting cold load, token rate, hit rate, peak RAM, and Engram-window traffic.
3. A/B of the elastic RAM slab against the retired static cap, with the 75% watchdog retained as a safety backstop rather than as the primary controller.

Until those milestones are measured, SlabLLM v4.0 remains the empirically supported baseline, and v4.1 remains a hardware-aware design grounded in the telemetry above.

## References to internal measurement records

1. SlabLLM internal report, *Qwen3.8 177B benchmark — 2026-12-24*: five-run table, cold load, hit rate, RAM, NVMe bandwidth, and trim rollback at 75.26%.
2. SlabLLM engineering notes, December 24, 2026: four-handle pooling 1,258 → 2,630 MB/s; concurrent-load telemetry, 30 samples / 58.48 s; latency cliff across NVMe, USB, and Wi-Fi.

No external laboratory rerun is claimed.
