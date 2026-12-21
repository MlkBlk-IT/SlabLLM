# `PROGRESS.md` — Journal vivant `SlabLLM` & Écosystème `MlkBlk-IT`

> **Règle d'or** : seuls des chiffres réellement mesurés sur la machine cible (`TECH`) figurent ici. Tout ce qui n'est pas encore mesuré est marqué `NON MESURÉ`. Ce document est la source de vérité vivante avant chaque mise à jour de la monographie PDF.

---

## 1. Machine de référence (`TECH`)

- **Modèle** : Dell Latitude 5420 · Windows 11 Build `26300`
- **CPU** : Intel Core `i7-1185G7` (4C / 8T, AVX-512F + AVX-512 VNNI + FMA)
- **RAM** : `31,39 Go` DDR4-3200 utilisables (`35,35 Go/s` mesurés @ 8T)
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
  - **Modèle Dense `Muse-Glimmer-1.5-30B` (`14,61 GiB` Dense, `--max-sys-ram-pct 85`)** : **`1,88 tok/s` decode médian** (`1,97` max = **81 % du plafond physique DDR4-3200 de `2,42 tok/s`**), **`4,27 tok/s` prefill**, **`13,6 s` load**, **`22,02 Go` (`70,1 %`) RAM**, retour propre à `7,93 Go`.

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
