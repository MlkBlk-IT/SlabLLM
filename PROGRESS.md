# `PROGRESS.md` — Journal vivant `SlabLLM` & Écosystème `MlkBlk-IT`

> **Règle d'or** : seuls des chiffres réellement mesurés sur la machine cible (`TECH`) figurent ici. Tout ce qui n'est pas encore mesuré est marqué `NON MESURÉ`. Ce document est la source de vérité vivante avant chaque mise à jour de la monographie PDF.

---

## 1. Machine de référence (`TECH`)

- **Modèle** : Dell Latitude 5420 · Windows 11 Build `26300`
- **CPU** : Intel Core `i7-1185G7` (4C / 8T, AVX-512F + AVX-512 VNNI + FMA)
- **RAM** : `31,39 Go` DDR4-2667 (configured; mixed 2667+3200 DIMMs) utilisables (`35,35 Go/s` mesurés @ 8T)
- **GPU** : Intel Iris Xe intégrée (**0 Go VRAM dédiée**)
- **Stockage** : `D:` Kingston `SNV3S1000G` NVMe (`1 850,29 Mo/s` Overlapped 1 Mo Q8) · `E:` Sabrent USB/UASP (`958,32 Mo/s`, `dualDriveViable = false`)

---

## 2. `SlabLLM v1.1.0` — Patch `ggml` / `llama.cpp` LIVRÉ & VÉRIFIÉ (`2026-12-21`)

- **Branche locale** : `D:\llama.cpp` (`slabllm-v1.1` basée sur `d0a75b3`), compilée en Release MSVC 2022 + Ninja + `-DGGML_NATIVE=ON` (`[76/76]`, `exit 0`).
- **Patch portable exporté** : [`patches/slabllm-v1.1-directio-ramcap.patch`](patches/slabllm-v1.1-directio-ramcap.patch) (`4 files changed, 142 insertions(+), 1 deletion(-)`).
- **Script communautaire 1-commande** : [`scripts/bench_vs_mmap.py`](scripts/bench_vs_mmap.py) (`0` dépendance externe, Win / Mac / Linux).
- **RFC prête pour `ggml-org/llama.cpp`** : [`docs/RFC_LLAMA_CPP_UPSTREAM.md`](docs/RFC_LLAMA_CPP_UPSTREAM.md).
- **Ce que le patch apporte** :
  1. `src/llama-mmap.cpp` : vrai Direct-I/O sans cache OS sur **macOS Apple Silicon** via `fcntl(fileno(fp), F_NOCACHE, 1)`.
  2. `common/common.{h,cpp}` + `common/arg.cpp` : flags `--max-sys-ram-pct <20..98>` et `--max-sys-ram-strict` (`LLAMA_ARG_MAX_SYS_RAM_*`) + sonde RAM physique live (`GlobalMemoryStatusEx` / `mach` / `/proc/meminfo`) + auto-bascule `auto → dio` avant saturation du Standby Cache OS.
- **Vérifications réelles exécutées** :
  - **Refus strict** (`--max-sys-ram-pct 60 --max-sys-ram-strict` sur `Qwen3-30B` `17,28 GiB`) : sortie propre en **`0,06 s`** (`exit 1`, zéro crash).
  - **Auto-bascule `auto → dio` sur `Qwen3-Coder-30B-A3B` (`17,28 GiB` MoE, `--max-sys-ram-pct 85`)** : **`12,16 tok/s` decode** (`13,09 tok/s` avec build multi-ISA `b13560 -lm dio`), **`15,64 s` load**, **`26,95 Go` (`85,8 %`) RAM** — contre **`31,19 Go` (`99,4 %`) / `32,26 s` / `11,66 tok/s`** sur LM Studio.
  - **Modèle Dense `Muse-Glimmer-1.5-30B` (`14,61 GiB` Dense, `--max-sys-ram-pct 85`)** : **`1,88 tok/s` decode médian** (`1,97` max = **81 % du plafond physique DDR4-2667 (configured; mixed 2667+3200 DIMMs) de `2,42 tok/s`**), **`4,27 tok/s` prefill**, **`13,6 s` load**, **`22,02 Go` (`70,1 %`) RAM**, retour propre à `7,93 Go`.

---

## 3. Tableau récapitulatif des duels face à LM Studio (`2026-12-21`)

Protocole commun : prompt *« En deux phrases, explique pourquoi le ciel est bleu. »*, `temperature 0.0`, `ctx 2048`, CPU seul (`--gpu off` sur LM Studio), sans outils MCP, **1 warmup + runs mesurés**.

| Modèle | Runtime / Mode | RAM PC max (sur `31,39 Go`) | Load | Prefill (`t/s`) | Decode (`t/s`) |
|---|---|---:|---:|---:|---:|
| **`MiniCPM5-15B-A2.5B`** (`8,49 GiB` MoE) | **LM Studio** (`--gpu off`) | `24,88 Go` (`79,3 %`) | `9,73 s` | `NON EXPOSÉ` | `15,04` |
| **`MiniCPM5-15B-A2.5B`** (`8,49 GiB` MoE) | **`AVX-512 Studio`** (`b13560`, KV `q8_0`) | **`17,21 Go` (`54,8 %`, `-7,67 Go`)** | **`2,21 s`** (`4,4×`) | **`42,93`** | **`15,35`** |
| **`Qwen3-Coder-30B-A3B`** (`17,28 GiB` MoE) | **LM Studio** (`--gpu off`, `mmap`) | `31,19 Go` (**`99,4 %`** — `200 Mo` libres) | `32,26 s` | `NON EXPOSÉ` | `11,66` |
| **`Qwen3-Coder-30B-A3B`** (`17,28 GiB` MoE) | **`llama.cpp` + `SlabLLM v1.1.0`** (`dio` / auto-`dio`) | **`26,03–26,95 Go` (`82,9–85,8 %`)** | **`14,6–15,6 s`** (`2,2×`) | **`20,1–34,3`** | **`12,16–13,09`** |
| **`Qwen3-Coder-30B-A3B`** (`17,28 GiB` MoE) | **`SlabLLM v1.0/1.1` (`slab-core` NVMe slab `70 %`)** | **`~18,5 Go` (`59,0 %`, `-12,7 Go`)** | **`0,60 s`** (`53×`) | `2,92` | `4,03` |
| **`Muse-Glimmer-1.5-30B`** (`14,61 GiB` Dense) | **`SlabLLM` `slab-core` (`SpecK4`, cap `70 %`)** | **`69,2 %`** | `11,09 s` | `1,79` | `1,46` |
| **`Muse-Glimmer-1.5-30B`** (`14,61 GiB` Dense) | **`llama.cpp` + `SlabLLM v1.1.0`** (`--max-sys-ram-pct 85`) | **`22,02 Go` (`70,1 %`)** | `13,60 s` | **`4,27`** | **`1,88`** (`1,97` max) |
| **`gemma-4-12B-coder`** (`6,99 GiB`, `ctx 8192`, 3 tours) | **LM Studio** (`--gpu off`, sans vision) | `21,35–22,04 Go` (`68–70 %`) | `9,26 s` | `NON EXPOSÉ` | `3,82 → 3,66 → 3,38` *(TTFT `4,8 → 8,1 → 11,7 s`)* |
| **`gemma-4-12B-coder`** (`6,99 GiB`, `ctx 8192`, 3 tours) | **`AVX-512 Studio`** (`SlabLLM v1.1.0` + `mmproj-F16`) | **`21,42 Go` (`68,2 %`)** | — | **`22,5 / 20,7 / 20,7`** | **`4,20 → 4,20 → 4,10`** (`+10% / +15% / +21%`, TTFT `5,7 → 4,3 → 5,8 s` = **`2×` plus réactif** au T3, Q3 runtime exacte) |
| **`GLM-4.7-Flash`** (`16,89 GiB` MoE, `ctx 8192`, 3 tours) | **LM Studio** (`--gpu off`) | `31,10 Go` (**`99,1 %`** — `290 Mo` libres) | `36,00 s` | `NON EXPOSÉ` | `7,26 → 8,51 → 8,02` *(TTFT `6,26 → 1,23 → 1,28 s`)* |
| **`GLM-4.7-Flash`** (`16,89 GiB` MoE, `ctx 8192`, 3 tours) | **`AVX-512 Studio`** (`SlabLLM v1.1.0` · `Force Load`) | `NON MESURÉ` *(éjecté avant lecture)* | — | **`8,0 / 21,4 / 22,1`** | **`10,2 → 10,8 → 10,7`** (**`+27 %` à `+40,5 %`**, TTFT `9,40 → 0,76 → 0,84 s` = **`1,5–1,6×` plus réactif** T2–T3) |

---

## 4. Bugs connus à corriger dans `AVX-512 Studio` (`v6.2.0-preview`)

1. **`backend/server.py`** — adapter la garde d'admission RAM lors de `/api/engine/load` quand `engineId == "slab-llm-nvme"` (utiliser le budget slab borné `<= 70 %`).
2. **`backend/engine.py`** — préserver `engine\slab-core.exe` lors d'une mise à jour moteur `llama.cpp` (`b13560`/`b13561`) + intégrer les nouveaux flags `--max-sys-ram-pct` du patch `v1.1.0`.
3. **Conscience du runtime actif** — injecter `Active runtime: <engine> <ver> | Model: <name>` dans le `systemPrompt` + ajouter la détection `:1235` et `SlabLLM` dans `ACT-AI`.
4. **Re-vérification KV cache LM Studio** — confirmer si les `-7,67 Go` sur `MiniCPM5-15B` persistent avec `q8_0` forcé aussi dans LM Studio et à froid après reboot.

---

## 5. Prochaines priorités

- [x] **P0 — `SlabLLM v1.1.0` (`ggml` / `llama.cpp` patch + bench + RFC)** : **FAIT (`2026-12-21`)**.
- [ ] **P1 — Publier la RFC sur `ggml-org/llama.cpp` Discussions** + partager `scripts/bench_vs_mmap.py` pour recueillir **10 retours externes** (Windows, Mac Apple Silicon, Linux).
- [ ] **P2 — `AVX-512 Studio v6.2.0-preview`** (4 correctifs Section 4 + signature Microsoft Artifact Signing).
- [ ] **P2 — Monographie PDF édition `2026.12.2`** (intégrer la Section 2 & 3).

## SlabLLM v5.0 validation — 2026-12-24 (PARTIAL)

- Built `D:/llama.cpp/build-slab-clang/bin/llama-server.exe` with Ninja `-j 4`; exit 0; SHA-256 `B71C8DB703B2789EAB3DF4679EE9B5A491ECDB94CB3EC2FF979C79A2777AF02F`. `git diff --check` exit 0. Active config: CPU x64 + Vulkan; CUDA and AVX2-only builds not run.
- Added v5 telemetry and routing-aware eviction/prefill logic while retaining v4.2.1 PDH handling; proactive yield at cap−3 percentage points and +512 MiB reserve while a large non-expert mmap tensor is retained.
- Qwen3.8-177B clean runs: arena 9501.67 MiB / 9464 slots, cold load 10.73 s, PP 1.331 / 1.672 t/s, TG 0.944 / 0.969 t/s, hit 41.874% / 44.461%, peak RAM 72.62%. This clean run was before the final v5 link; a separate v5 human run peaked at 72.62%, TG 0.919 t/s, but answer was truncated. Cited v4.0 target 1.31–1.42 t/s was not met.
- QA status: OLMoE incomplete/wrong language; LFM incoherent; Granite factually incorrect; Qwen4 cold hallucinated a tool command; Qwen4 warm incomplete/overlong; Qwen177 answer truncated. Idle sleep showed RAM/slots zero then reallocated on wake, but harness exited 1 in disposed-client cleanup. Overall **PARTIAL / QA FAIL**, not release-ready.
- Full measurements and caveats: `logs/v50_validation_20261224/FINAL_REPORT_V50.md`; implementation notes: `docs/SLABLLM_V5_ARCHITECTURE.md`.
- Next: fix output/harness settings, rerun controlled human QA on the final SHA, verify warm profile and counters, then run AVX2/Vulkan/CUDA where hardware/toolchains permit, Asus validation and release packaging.

## SlabLLM v5.0.1 one-pass status — 2026-12-24

- Patched proactive RAM yield to cap−1.5 percentage points, with 1500 ms between proactive yields and hysteresis target cap−2.2 points (72.8% at a 75% cap). Hard-cap check is `used_pct >= cap_pct`; large retained non-expert mmap reserve remains +512 MiB. Source backup: `ggml/src/ggml-slab.cpp.bak.20261224-155855`.
- Final AVX512-dynamic/Vulkan binary SHA-256: `61FFE529AC7CB44D8F13340E403F38A363FA782D50DC69516E5C281C75B5EB92`. AVX2/Vulkan binary SHA-256: `999FF680A6E50BD92D69E2DA28FB72F7900B5AD02A1DE6C8CC44239E6EFB4547`. Both builds linked successfully with Ninja `-j 4`. CUDA Toolkit / `nvcc` absent locally.
- Qwen4-35B-A3B via `/v1/chat/completions` with template thinking disabled: cold/no-profile PP/TG 6.976/4.576 t/s, hit 88.418%, 132 output tokens, finish `stop`, peak RAM 63.28%. Warm-profile process PP/TG 6.636/4.272 t/s, hit 86.076%, 102 tokens, finish `stop`, peak 64.62%; log confirmed 64 profile entries loaded. Both passed completeness; the second suggestion concerns sustained writes.
- Qwen3.8-177B clean 128-token request: cold load 16.03 s; PP 1.529 t/s; TG 1.189 t/s; hit 55.974%; arena 10765 MiB / 10722 slots; 69 proactive yields and 90 total yields. WMI sampled peak RAM 74.97%; internal sampler logged 75.2% on **3 occurrences in log** (not once). **FAIL** requested <=74.5% RAM target; hard-cap yield fired. Final QPC p50/p95 3.385/7.506 ms; lookahead 6777/1548; prefill bypasses 8837; ClassLRU protections 116107.
- SlabStudio Portable binary and 22 DLLs synced with per-file backups; executable SHA matches the release AVX512/Vulkan binary. `/api/health` and UI root returned HTTP 200. `/api/slab/stats` returned 200 while no model was loaded (`enabled=false`). The source API preserves runtime `engine_version`, the portable app has since been rebuilt with that change, and an explicit **Compute Backend** selector (Auto / CPU / Vulkan / CUDA) is now validated in SlabStudio-Portable v5.0.1 (live `/api/slab/stats` returned `engine_version=5.0.1` against a loaded server). CUDA is unavailable locally.
- Added `release/v5.0.1/asus_test_kit/run_asus_3engine_bench.ps1` (syntax-checked; not run on the Asus) and `.github/workflows/llama-server-matrix.yml` for future CPU AVX512, CPU AVX2, Vulkan, CUDA artifacts (workflow not run).
- Build setup downloaded llama.cpp UI assets automatically during the first AVX2/Vulkan build despite the no-download constraint; subsequent build steps reused the cached assets. No compiler/toolkit was installed locally.
- Overall status: **NOT RELEASE READY** until Qwen177 RAM <=74.5%, CUDA/Vulkan CI artifacts, and SlabStudio backend selection + live v5 stats validation are addressed.
- Full evidence and checks: `release/v5.0.1/RELEASE_READINESS_REPORT.md`.

## Asus Cross-Machine A/B/C Validation (2026-12-24, n=1)

> Source: rapport Asus fourni par l'utilisateur (machine non accessible à l'outillage de release ; G: non monté au moment de l'archivage). Chiffres **revendiqués par l'utilisateur**, non re-mesurés ici. Archive : `release/v5.0.1/asus_bench_20261224/`.

Machine cible : Intel Core `i7-11800H` (8C / 16T), `15.73 GiB` RAM, `NVIDIA RTX 3050 Ti` (`4 GiB` VRAM), Windows 11 tiers. Modèle `Qwen4-35B-A3B-UD-IQ2_M` (`24.79 GiB`, 2 shards, = `1.58×` RAM physique), stagé NVMe puis supprimé (`cleanup_verified = True`). Protocole identique : même binaire, même GGUF, `seed=42`, `temp=0`, `c=2048`.

| Profil | Load | PP t/s | TG t/s | Total (load+inf) | RAM OS post-load | VRAM | Hit % | Réponse |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **A** stock `mmap` CPU (`--slab-moe-mb 0`) | 72.8 s | 3.61 | 5.15 (213 tok) | 125.0 s | `15.6 / 15.7 GiB` (`99.0 %`) | n/a | 0 % | cohérente (213 tok) |
| **B** SlabLLM v5.0.1 CPU (`--slab-moe-mb -1`, cap 75 %) | **6.05 s** (`12.0×`) | **7.99** (`2.21×`) | **9.80** (`1.90×`, peak `11.77`) | **32.7 s** (`3.82×`) | `3.8 GiB` (`24.4 %`), capped `<= 73.8 %` (6 yields) | n/a | **91.09 %** | identique à A (213 tok) |
| **C** SlabLLM v5.0.1 Vulkan (`RTX 3050 Ti 4 GiB`, `-ngl 99`) | **12.1 s** (`6.0×`) | 1.72 | **10.97** (`2.13×`, peak `15.75`) | 58.6 s (256 tok) | `4.9 GiB` (`31.2 %`), 0 yield | `2361 / 4096 MiB` | **90.65 %** | cohérente (256 tok) |

Compteurs v5.0.1 : A/B arena CPU `6206.3 MiB`, hit `91.09 %`, wave_prefill_dedups `21 342`, late_layer_protections `864 330`, gate_mass_evictions `1 833` ; C arena Vulkan `5553.0 MiB`, hit `90.65 %`.

Nuances honnêtes : (1) prefill Vulkan plus lent (`1.72` vs `7.99 t/s`) — cold `-ngl 99` sur 4 GiB ajoute transferts/synchros (23.3 s vs 5.0 s) avant que le decode ne monte à `10.97–15.75 t/s` ; (2) Run C réchauffé par `.slabwarm` (`warm_profile loaded ... entries=64` sauvegardé par Run B) — A et B 100 % froids ; (3) `n = 1` run/profil, RAM OS issue des logs moteur (le poller WMI a renvoyé `n/a`) ; (4) asymétrie thermique : A après 72.8 s à 99 % RAM (throttling possible), C chaud → le « 12× » B/A est un meilleur-cas-pour-B / pire-cas-pour-A.
