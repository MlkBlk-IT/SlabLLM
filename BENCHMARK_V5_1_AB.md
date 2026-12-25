# SlabLLM — A/B Benchmark `v5.0.1` vs `perf-v5.1` (2026-12-25)

Controlled A/B on the **same host**, **same model**, **same deterministic prompt**, **one `slabllm-server.exe` at a time** on `:18099`.

- **Host**: Dell Latitude 5420 · `i7-1185G7` (4C/8T AVX-512F/VNNI) · `31.39 GiB` RAM · CPU-only (`--device none -ngl 0 --no-op-offload`) · Kingston `SNV3S1000G` NVMe (`D:`)
- **Model**: `D:\AI\Gemma-4-26B-A4B\google_gemma-4-26B-A4B-it-Q4_K_M.gguf` (`15.865 GiB`, Q4_K_M)
- **Flags**: `-c 8192 -t 4 -tb 4 -b 512 -ub 256 -ctk q8_0 -ctv q8_0 -fa on --poll 10 --slab-moe-mb -1 --max-sys-ram-pct 75 --slab-warm-profile off`
- **Prompt/decoding**: identical prompt (`303` tokens), `temperature=0`, `seed=42`, `top_k=1`, `n_predict=160`, `cache_prompt=false`
- **Protocol**: sequential A then B, 15 s cooldown, 0 `slabllm-server` process before/after each run, same harness (`D:\SlabLLM\build-v5.1\bench_ab_v51.py`), launcher `D:\Temp\run_ab_v51.ps1`, raw JSON `D:\Temp\ab_v51_results.json`
- **Binaries**:
  - A = `D:\SlabLLM\build-v5.1\bin-v501\slabllm-server.exe` (frozen v5.0.1; launcher SHA-256 `61FFE529…5EB92`, `ggml-base.dll` `ca5ce5fc58d493ac8acc00fb11a21952038c031c480ea25e5c4158dc6b858918`)
  - B = `D:\SlabLLM\build-v5.1\bin\slabllm-server.exe` (perf-v5.1 worktree `D:\SlabLLM\build-v5.1-src`, branch `perf-v5.1`; same launcher, rebuilt `ggml-base.dll` `82de3c17e3b75648702fa4a1b92bf91029fc3d8c7b0d4e77444d829cadee42f0`)
  - `D:\SlabLLM\release\v5.0.1\` untouched (no file written there).

## 1. Raw measured results

| Metric | v5.0.1 (A) | perf-v5.1 (B) | Delta (B − A) |
|---|---:|---:|---:|
| Load (s) | 7.103 | 6.616 | −0.487 s (−6.9 %) |
| Prefill `prompt_ms` (ms) | 19 337.8 | 14 812.4 | −4 525.4 ms (−23.4 %) |
| **Prefill PP (t/s)** | 15.669 | 20.456 | **+4.787 t/s (+30.6 %)** |
| Decode `predicted_ms` (ms) | 49 085.7 | 44 409.3 | −4 676.4 ms (−9.5 %) |
| **Decode TG (t/s)** | 3.239 | 3.580 | **+0.341 t/s (+10.5 %)** |
| Total wall (ms) | 68 427.0 | 59 227.1 | −9 199.9 ms (−13.4 %) |
| **Cache hit rate (%)** | 70.611 | 75.896 | **+5.285 pts** |
| Cache hits / misses | 61 732 / 25 694 | 66 353 / 21 073 | +4 621 / −4 621 |
| Total evictions | 25 033 | 18 391 | −6 642 (−26.5 %) |
| `gate_mass_evictions` | 25 033 | 12 628 | −12 405 (−49.6 %) |
| `classlru_protections` | 41 416 | 70 010 | +28 594 |
| `prefill_bypasses` | 6 851 | 6 358 | −493 |
| XPF submitted | 3 486 | 6 053 | +2 567 |
| Lookahead submitted | 2 394 | 293 | −2 101 (−87.8 %) |
| Lookahead hits | 551 | 169 | −382 |
| **Lookahead precision (%)** | 23.02 | 57.68 | **+34.66 pts** |
| NVMe read (MiB) | 52 091.7 | 40 860.7 | −11 231.0 (−21.6 %) |
| NVMe read time (ms) | 51 542.8 | 36 590.2 | −14 952.6 (−29.0 %) |
| **NVMe BW (MiB/s)** | 1 010.6 | 1 116.7 | **+106.1 (+10.5 %)** |
| `io_wait_ms` | 31 795.7 | 22 254.6 | −9 541.1 (−30.0 %) |
| `victim_ms` / `prepare_ms` / `moe_op_ms` | 799.5 / 2 926.7 / 50 920.9 | 420.4 / 2 329.7 / 39 729.6 | −379.1 / −597.0 / −11 191.3 |
| `repack_ms` | 0.0 | 0.0 | 0 |
| Arena RAM (MiB) / slots | 4 728.7 / 2 504 | 5 299.4 / 2 806 | +570.7 / +302 |
| `ram_trims` / `parked_slots` / `elastic_yields` | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| `RAM cap exceeded` messages | 0 | 0 | 0 |
| **OS RAM peak WMI (%)** | 69.55 (21.83 GiB) | 71.33 (22.39 GiB) | +1.78 pts (both **< 75 %**) |
| `/slab/stats` latency p50 (ms) | 2.62 | 2.41 | −0.21 |
| `/slab/stats` latency p95 (ms) | 20.37 | 18.33 | −2.04 |
| **`/slab/stats` latency max (ms)** | **967.68** | **104.27** | **−863.41 (−89.2 %)** |
| `/slab/stats` latency mean (ms) | 12.12 | 6.15 | −5.97 |
| `/slab/stats` polls / errors | 410 / 0 | 367 / 0 | — |
| Final I/O tier / handles | `SLOW` / 1 | `FAST` / 4 | — |
| Final `p50_ms` / `p95_ms` (I/O window) | 2.301 / 11.080 | 2.764 / 6.570 | — |
| Initial probe (`SLAB_V42_PROBE`) | `samples=32 p95_ms=0.247` | `samples=32 p95_ms=0.451 bw_mbs=182.2 tier=0 fast_lim_ms=14.0 slow_lim_ms=25.0` | — |
| Output SHA-256 (first 16 hex) | `37c6d495b2cbb010` | `37c6d495b2cbb010` | **identical** (160/160 tokens) |

Decoding determinism check: both sides produced the exact same 160 tokens (`content_sha` equal), i.e. the 5 pépites change I/O/eviction/lookahead behaviour only, not the AVX-512 math.

## 2. Pépite → observable effect in this run

| # | Pépite (ggml-slab.cpp, perf-v5.1) | Observable in A/B |
|---|---|---|
| 1 | `SlabIoWindow::tier` adaptatif sur débit (`set_probe_baseline`, `fast_ms_limit`/`slow_ms_limit`, fenêtre MB/s + hystérésis) | A finit en `SLOW / 1 handle` à `p95 11.08 ms` ; B reste en `FAST / 4 handles` à `p95 6.57 ms` → +10.5 % BW NVMe, −29 % temps de lecture |
| 2 | `gate_mass` sur compteur `token_step` (et non le tick), `note_route` ignoré en prefill, `prefill_insert`/`freq==0` filtrés dans `reserve_victims` | `gate_mass_evictions` 25 033 → 12 628 (−49.6 %), hit-rate 70.61 → 75.90 % (+5.29 pts), `classlru_protections` 41 416 → 70 010 |
| 3 | Lookahead N+1 : table Markov `transitions` réellement lue + seuil de confiance + disjoncteur de précision + drain `complete_inflight` non bloquant | soumissions 2 394 → 293 (−87.8 %), précision 23.02 → 57.68 %, lectures NVMe −21.6 % |
| 4 | `follow_ram_cap` : cible `cap−2.5` / `cap−3.5`, hystérésis unpark `cap−4.5`, `pages_input` retiré du `need` | 0 `RAM cap exceeded`, 0 `elastic_yields`, 0 `ram_trims`, pic 71.33 % (< 75 %) |
| 5 | `g_slab.mtx` relâché autour de `WaitForMultipleObjects` | `/slab/stats` max 967.68 → 104.27 ms (−89.2 %), p50 2.62 → 2.41 ms, 0 erreur sur 367–410 polls |

## 3. Honest caveats

- **n = 1 par côté** dans ce run (`-c 8192`, `n_predict 160`) ; ordre A puis B avec 15 s de cooldown, pas de contre-run B→A à cette configuration. Les deltas restent cohérents avec les runs antérieurs `slab_moe_mb=5120 / -c 2048 / n=128` (`D:\SlabLLM\build-v5.1\bench_gemma4_5120.json`, `bench_gemma4_5120_ba.json`), où le même sens de variation est observé.
- Le gain `PP +30.6 %` est un gain **système** (moins d'I/O gaspillée + moins d'évictions), pas un changement de noyau de calcul : `repack_ms=0`, `moe_op_ms` baisse parallèlement à `nvme_read_ms`.
- Le pic RAM OS de B est **+0.56 GiB** plus haut (arène plus grande : 2 806 vs 2 504 slots) mais reste à `71.33 %`, sous le plafond 75 % et sous la cible `<= 74.5 %`.
- Le binaire `slabllm-server.exe` (10 240 B, lanceur) est **identique** entre A et B (`61FFE529…`); l'écart provient du `ggml-base.dll` recompilé (`82de3c17…` vs `ca5ce5fc…`).
- `perf-v5.1` reste sur la branche de travail `D:\SlabLLM\build-v5.1-src` — **aucune publication, aucun `git push`, `release\v5.0.1\` non modifié**.
