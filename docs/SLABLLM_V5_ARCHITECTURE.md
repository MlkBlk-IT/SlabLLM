# SlabLLM v5.0 architecture and measured status

Date: 2026-12-24. This note documents the code and observed runs in `D:/llama.cpp` and `D:/SlabLLM/logs/v50_validation_20261224/`.

## Runtime path

Dense tensors and KV use the normal llama.cpp placement rules (`-ngl` controls layer offload when a GPU backend is available). Eligible MoE expert tensors use Slab-managed CPU RAM backed by their file ranges on NVMe. The active validation binary was CPU x64 with Vulkan enabled; CUDA was not enabled. This does not establish that every GPU/KV and expert placement combination is validated.

## RAM accounting and PDH

`Memory\Pages Input/sec` can rise from normal file-backed/mmap reads. SlabLLM v4.2.1 keeps that counter from independently forcing the tiny fallback arena or runtime slot parking. Initialization uses OS-reported physical memory and the configured cap/headroom; runtime yield considers the hard cap and real headroom, with Pages Output/sec as an additional pressure signal only near the cap. The v5 proactive cushion begins at `cap_pct - 3.0` (72% for a 75% cap), and the arena reserve gains 512 MiB when the model path identifies a retained large non-expert mmap tensor. The yield aims below the trigger to leave room for OS activity; it does not guarantee a fixed upper bound on every sample.

Observed on Qwen3.8-177B: v5 run peaked at 72.62% sampled RAM and logs showed yields at 72.0–72.7%. The earlier clean run allocated 9501.67 MiB (9464 slots) and did not use a 20 MiB fallback. That clean run predates the final v5 binary, so these observations are separate evidence, not one combined final-binary validation.

## Gate-mass and late-layer scoring

The route tracker keeps decaying per-slot gate mass. Each routing observation adds its weight (or fallback weight 1); decay uses `gamma = 2^(-1/64)`. The eviction score uses the accumulated mass to bias retention toward frequently routed experts. The last 30% of parsed MoE layers receives a protection multiplier. `gate_mass_evictions` counts evictions of slots with nonzero mass, not proof that gate mass alone selected each victim. `late_layer_protections` counts score/protection applications, not unique layers or victims. Layer indices are parsed from recognized `blk.N` projection tensor names; names that do not match this convention may not receive the late-layer bonus.

Warm profiles retain the existing V42 reader compatibility and add V50 metadata. The profile path orders entries using the tracked mass. Validation observed a V42 profile load and a generated Qwen4 `.slabwarm`; warm profile behavior was not exhaustively validated across models.

## Wave prefill

During multi-token prefill, routed expert IDs are aggregated per expert and the resulting unique expert work is ordered by file offset before asynchronous reads. `wave_prefill_dedups` counts repeated rows collapsed into the aggregate (`rows - 1`); it is not a count of arbitrary repeated `(layer, expert)` tuples. Ordering by offset is intended to improve adjacent I/O locality, but this run set does not include a controlled I/O benchmark proving a throughput gain.

## Telemetry and compatibility

The v5 banner is `SlabLLM Engine v5.0`. Existing `/slab/stats` JSON keys remain, with these appended fields:

- `gate_mass_evictions`
- `late_layer_protections`
- `wave_prefill_dedups`
- `pages_output_s`

The stderr telemetry tag is `[SLAB_V50]` and includes QPC p50/p95, I/O tier/handles, input/output page rates, hit rate, yield count, and existing/new counters. Example Qwen human-run final snapshot: QPC p50/p95 `3.303/8.996 ms`, yield count 553, lookahead submitted/hits `26277/5645`, hit rate 44.6%.

## Research context

The implementation is an engineering adaptation, not a reproduction of the cited papers. APRO-MoE (arXiv:2612.16084), Nested-MoE (arXiv:2612.37744), and ESPA/LUMI (arXiv:2612.29160) are inspirations named in the task. arXiv:2612.12529 is titled “Do Mixture-of-Experts Transformers Repair Routing Errors?” and is a separate routing-error study; it should not be presented as direct evidence that late-layer eviction protection improves coherence. No benchmark here establishes causal gains from any paper-inspired heuristic.

The Windows PDH interpretation follows the user-provided Microsoft KB 139606 context; validate the exact platform counter semantics against the current Microsoft documentation before using this note as a general Windows reference.

## Build and validation status

Build command: `ninja -C D:/llama.cpp/build-slab-clang -j 4 llama-server`, exit 0. SHA-256: `B71C8DB703B2789EAB3DF4679EE9B5A491ECDB94CB3EC2FF979C79A2777AF02F`. `git diff --check` returned 0. Current build was CPU x64 + Vulkan; CUDA/AVX2-specific builds were not run.

The detailed per-model measurements, failed/incomplete QA results, benchmark caveats and raw log names are in `../logs/v50_validation_20261224/FINAL_REPORT_V50.md`. Overall status remains **PARTIAL / QA FAIL**, not release-ready.

## v5.0.1 proactive-yield update and release evidence (2026-12-24)

The v5.0.1 source changes the proactive trigger from cap−3.0 to cap−1.5 percentage points. With a 75% cap this is 73.5%. A steady-clock cooldown limits proactive yields to one per 1500 ms; the proactive reclaim target is cap−2.2 (72.8% at a 75% cap). Hard-cap pressure is checked at `used_pct >= cap_pct` and bypasses the proactive cooldown. The existing +512 MiB reserve remains active when a large non-expert tensor is retained in mmap.

The Qwen4-35B-A3B runs used `/v1/chat/completions`, `chat_template_kwargs.enable_thinking=false` and `reasoning_format=deepseek`. Cold/no-profile: PP/TG 6.976/4.576 t/s, hit 88.418%, 132 tokens, stop, peak RAM 63.28%. Warm-profile process: PP/TG 6.636/4.272 t/s, hit 86.076%, 102 tokens, stop, peak RAM 64.62%; the log confirms 64 profile entries loaded. Both answers were complete; the suggested TRIM/garbage collection technique applies mainly to sustained writes. The final Qwen3.8-177B 128-token run measured 1.189 t/s TG, 55.974% hit, 10765 MiB / 10722 slots, 69 proactive yields, and 90 total yields. WMI sampled peak was 74.97%; the internal sampler logged 75.2%, so the requested 74.5% ceiling failed.

Final local binaries: AVX512 dynamic dispatch + Vulkan SHA-256 `61FFE529AC7CB44D8F13340E403F38A363FA782D50DC69516E5C281C75B5EB92`; AVX2 + Vulkan SHA-256 `999FF680A6E50BD92D69E2DA28FB72F7900B5AD02A1DE6C8CC44239E6EFB4547`. Local `nvcc` is absent. The matrix workflow is prepared but unexecuted. The Asus kit script was syntax-checked only.

SlabStudio Portable received the AVX512/Vulkan server and 22 matching DLLs with backups. `/api/health` and `/` returned 200. The portable app has been rebuilt with the source-side `engine_version` preservation fix, and an explicit **Compute Backend** selector (Auto / CPU / Vulkan / CUDA) is now validated in SlabStudio-Portable v5.0.1: a live `/api/slab/stats` returned `engine_version=5.0.1` against a loaded server. Release status is tracked in `RELEASE_READINESS_REPORT.md`.
