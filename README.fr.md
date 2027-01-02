[English](README.md) · [Français](README.fr.md)

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/assets/slabllm-hero.svg"><img src="assets/slabllm-hero.svg" alt="SlabLLM" width="100%" /></a>

<div align="center">

[![Release](https://img.shields.io/github/v/release/MlkBlk-IT/SlabLLM?style=for-the-badge&labelColor=0b1f4d&color=34a853)](https://github.com/MlkBlk-IT/SlabLLM/releases)
[![MIT](https://img.shields.io/badge/License-MIT-fbbc04?style=for-the-badge&labelColor=0b1f4d)](LICENSE)
[![CPU](https://img.shields.io/badge/CPU--only-tested-4285f4?style=for-the-badge&labelColor=0b1f4d)](docs/open-research/INDEX.md)

</div>

**Inférence locale de modèles MoE sur NVMe.** SlabLLM met en cache les experts sous un budget RAM système. Les mesures ci-dessous proviennent d’un Dell sans GPU dédié.

## En bref

- Flint 40B, prompt court, 8,88 contre 4,36 tok/s stock dans la session de référence v3.8. Les sessions diffèrent.
- NemoChonk 95B (`UD-Q4_K_XL`, 49.72 GiB) : `3.22 t/s` (`v3.9` CLI), `3.10 t/s` cold (`v5.1.0` LIVE CLI, `70.2%` RAM), `2.0 t/s` TG / `7.4 t/s` PP (`71.4%` RAM) en preview `v5.2.0` GUI.
- Finition R, repack 0 ms sur les types couverts, 32 160 comparaisons par type rapportées. `raw_computes = 0` est un compteur, sans preuve autonome d’exactitude.
- Pic de la batterie 72,9792 %, soit 73,0 % arrondi. Le comparatif quatre moteurs atteint 71,64 % pour SlabLLM Studio.

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/assets/slabllm-benchmarks.svg"><img src="assets/slabllm-benchmarks.svg" alt="Historical benchmark chart" width="100%" /></a>

Graphique historique, protocole de la campagne indiqué dans la section des mesures archivées.

## Vérifier, reproduire, évaluer

Technical report / Rapport technique · [![PDF EN](https://img.shields.io/badge/PDF-EN-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf) / [![PDF FR](https://img.shields.io/badge/PDF-FR-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf)

LM Studio vs SlabLLM Studio · [![PDF EN](https://img.shields.io/badge/PDF-EN-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf) / [![PDF FR](https://img.shields.io/badge/PDF-FR-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf)

Four engines / Quatre moteurs · [![PDF EN](https://img.shields.io/badge/PDF-EN-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf) / [![PDF FR](https://img.shields.io/badge/PDF-FR-4285f4?style=flat-square&labelColor=0b1f4d)](docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf)

[Recherche ouverte et revue par les pairs](docs/open-research/INDEX.md)

[SlabLLM Studio-Portable](https://github.com/MlkBlk-IT/AVX512-Studio/releases)

## Démarrage rapide

[Téléchargements SlabLLM](https://github.com/MlkBlk-IT/SlabLLM/releases) · Commandes de compilation et d’inférence dans les archives ci-dessous.

<details>
<summary>Architecture, noyaux et historique</summary>

<div align="center">

<a href="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-hero.svg"><img src="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-hero.svg" width="100%" alt="SlabLLM v5.1.0 — Moteur LLM CPU Direct-I/O NVMe à RAM Bornée" /></a>

<br/>

**[English](README.md) · [Français](README.fr.md) · [Patch & RFC `llama.cpp` (`v1.1.0`)](docs/RFC_LLAMA_CPP_UPSTREAM.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks JSON](benchmarks/phase3_4models_5reps.json) · [Rapport technique v3.9 (historique) FR](docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf) · [EN](docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf) · [Téléchargements](https://github.com/MlkBlk-IT/SlabLLM/releases)**

</div>

---

## Pourquoi SlabLLM existe

Sur un ordinateur portable **32 Go sans carte graphique dédiée (0 GPU)**, lancer un modèle GGUF de **17 à 19 Go** avec un runtime classique (`llama.cpp -lm mmap`) fait saturer la RAM système à **98 %** (à cause du cache disque Windows non borné + `REPACK=1`) et ralentit le démarrage à froid à **32,5 secondes**. Les moteurs NVMe existants (`gdsllm`, `llm_upper`, `ntransformer`) exigent tous un **GPU NVIDIA CUDA**.

**SlabLLM** est un moteur d'inférence **open-source MIT de 930 Ko (zéro dépendance)** pour **Windows (AVX-512 VNNI), macOS (Apple Silicon) et Linux** qui :
- **Contourne complètement le cache disque OS** (`FILE_FLAG_NO_BUFFERING` Windows, `F_NOCACHE` macOS, `O_DIRECT` Linux) → **zéro gonflement caché de la RAM**.
- **Plafonne automatiquement la RAM totale du PC (ex. ≤ 70 %)** en gardant toujours ~30 % libres pour Windows et tes applis.
- **Accélère les modèles MoE** via un cache d'experts adaptatif (`LFU-Decay`) + `Block-Grouped Prefill` (**96,9 % de hit**, **+36 % plus rapide que `llama.cpp` en prefill**, **53× plus rapide au chargement : `0,61 s`**).
- **Fait tourner les gros modèles Dense (> RAM)** via streaming Ping-Pong NVMe asynchrone + **vérification spéculative multi-tokens sans perte (`Prompt-Lookup K=4`)** (**÷5,7 à ÷10 d'I/O SSD/token**, **×1,85 à ×4,15 plus rapide**, sortie bit-identique).
- **Nouveau en `v1.1.0` — Patch minimal `ggml` / `llama.cpp` ([`patches/slabllm-v1.1-directio-ramcap.patch`](patches/slabllm-v1.1-directio-ramcap.patch), `142+/1-` lignes)** : compatible immédiatement avec les **60+ familles open-weight et toutes les quants** (`Llama`, `Qwen`, `Gemma`, `DeepSeek`, `Mistral`, `Kimi`, `GLM`, `Nemotron`, `Muse-Glimmer`, `IQ*`, `MXFP4`, Metal, AVX-512). Ajoute **`F_NOCACHE` sur macOS**, le gouverneur live **`--max-sys-ram-pct`** / **`--max-sys-ram-strict`** et l'auto-bascule `auto → dio` (**`12,16–13,09 tok/s`** sur `Qwen3-Coder-30B-A3B` à `82,9–85,8 %` RAM vs **`99,4 %` / `32,26 s`** sur LM Studio ; **`1,88 tok/s`** sur `Muse-Glimmer-1.5-30B` Dense à `70,1 %` RAM). Script 1-commande : [`scripts/bench_vs_mmap.py`](scripts/bench_vs_mmap.py) · Détails : [`docs/RFC_LLAMA_CPP_UPSTREAM.md`](docs/RFC_LLAMA_CPP_UPSTREAM.md).
- **Intègre un serveur local OpenAI + Tool Calling MCP (`slab-core serve`)**, connecté nativement à **[SlabLLM Studio](https://github.com/MlkBlk-IT/AVX512-Studio)** et au bus **[Smart MCP Router + Unified Memory](https://github.com/MlkBlk-IT/unified-agent-env)**.

---

## SlabLLM v5.1.0 (2026-12-25, publie, mesure)

5 correctifs moteur dans `engine-src/ggml/src/ggml-slab.cpp` (palier d'E/S adaptatif sur le debit effectif, decroissance `gate_mass` indexee par token + filtre de pollution du prefill, lookahead Markov avec coupe-circuit de confiance et drain non bloquant, hysteresis du plafond RAM, mutex relache autour de `WaitForMultipleObjects`). Chaines de version alignees : `--version` affiche `SlabLLM Engine v5.1.0` et `GET /slab/stats` renvoie `engine_version: "5.1.0"`.

Deux archives plates dans `release/v5.1.0/dist/` :
- `SlabLLM-v5.1.0-win-x64-avx512-vulkan.zip` — SHA-256 ZIP `BE8C64FA20E3231F2040976C9A4B533E4496AD58569CFA8616C8C5BFEDFE8B07` ; `slabllm-server.exe` SHA-256 `9CA1A8DEE1D8195472C5BB7CB43CB3C1CBD7D4FE3539BA2ADAC38FB40665930C`.
- `SlabLLM-v5.1.0-win-x64-avx2-vulkan.zip` — SHA-256 ZIP `5EE317549D6AA09E8A5C86914ECB4B8032AC8C643B91877BAA3B11DB1671FBD9` ; `slabllm-server.exe` SHA-256 `AB7218AD3AB2650563B93CA3635C18E068FE8C612C4E9AFDF74D97D297502D9D`.

A/B meme machine vs v5.0.1 (baseline) (`-c 8192`, Gemma-4-26B-A4B Q4_K_M, `temp=0`, `seed=42`, `n_predict=160`, `--max-sys-ram-pct 75`, n=1 par cote) : prefill `15,669 -> 20,456 t/s` (+30,6 %), decode `3,239 -> 3,580 t/s` (+10,5 %), hit rate `70,61 -> 75,90 %` (+5,29 pts), trafic lecture NVMe `-21,6 %`, pire latence `/slab/stats` `967,68 -> 104,27 ms` (-89,2 %), pic RAM `69,55 -> 71,33 %` (< plafond 75 %), sortie identique sur 160 tokens (`content_sha 37c6d495b2cbb010`). Table complete : [`BENCHMARK_V5_1_AB.md`](BENCHMARK_V5_1_AB.md).

---

## SlabLLM v3.9 (2026-12-23, historique, mesures)

Etat du moteur : branche `slabllm-v39`, compile avec Clang/LLVM 23.1.7, 14 `ggml-cpu-*.dll`, 0 import `libomp140`, SHA-256 du serveur `CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5`.

Machine de test : Dell Latitude 5420, Core i7-1185G7, 32 Go de RAM, sans carte graphique dediee, Windows 11, CPU seul, 4 threads, `temperature=0`, `top_k=1`, `seed=42`, 64 tokens generes. Plafond RAM 75 %. Un run par ligne sauf mention. Donnees brutes : `benchmarks/v39/` dans l'arbre de developpement (pas encore publiees dans ce depot).

| Modele | Run | Decode SlabLLM v3.9 | Decode reference | RAM max | Controle de sortie |
|---|---|---:|---:|---:|---|
| Flint 40B `Q4_K_M` | prompt court | `8.88 tok/s` | `4.36 tok/s` `llama.cpp` stock (session v3.8) | `71.7 %` | identique au stock, ecart logprob `0.000000` |
| Flint 40B `Q4_K_M` | prompt long (~3 100 tokens) | `7.25 tok/s`, TTFT `68.1 s` | `4.51 tok/s`, TTFT `144.4 s` stock (session v3.8) | `72.2 %` | identique au stock |
| NemoChonk 95B `UD-Q4_K_XL` (49.72 GiB, 2 splits) | v3.9 CLI court / soutenu | `3.22` / `3.20 tok/s` | v5.1.0 LIVE CLI: `3.10 t/s` cold (`70.2%` RAM); v5.2.0 preview GUI: `2.0 TG / 7.4 PP` (`71.4%` RAM) | `72.0` / `72.2 %` | identique a v3.8 et au chemin repack |
| Qwen4-35B-A3B `UD-IQ2_M` | court / long | `4.77` / `4.58 tok/s` | `5.04` / `4.61 tok/s` stock, meme session | `54.8` / `69.9 %` | identique au stock, ecart logprob `0.000000` |
| Qwen3-Coder-30B-A3B | court / long | `13.09` / `6.17 tok/s` | `11.42` / `6.02 tok/s` v3.8, meme session | `62.2` / `72.1 %` | identique a v3.8 (court) |

Changements depuis v3.8 :

- **Noyaux GGUF brut avec l'ordre flottant du stock (« R »)** pour `Q4_K`, `Q2_K`, `Q4_0`, `IQ4_NL`, `MXFP4`. Les experts sont calcules directement depuis les octets GGUF, donc le temps de repack est de `0 ms`. Test unitaire : `32 160` comparaisons par type contre le noyau repacke stock, `0` difference, sur les builds `icelake`, `skylakex` et `haswell` (`Q2_K` n'est pas repacke sur `haswell`). `raw_computes = 0` sur tous les runs.
- **Fusion gate + up, niveau 1** : le second `MUL_MAT_ID` d'une paire reutilise l'entree quantifiee et le routage du premier. Active sur Flint, Qwen4, Qwen3-Coder et LFM2.5. Son gain propre n'est pas encore isole.
- **Correction du hash de la table des slots** : l'ancien hash ne gardait que l'index d'expert, chaque recherche parcourait de longues chaines sur le thread 0 pendant que les autres threads attendaient. Le decode Qwen4 passe d'environ `-27 %` contre stock (v3.8) a `-5.4 %` (court) et `-0.7 %` (long) dans la meme session.
- **RAM** : pic le plus haut sur toute la batterie `72.9 %`. Une arene de 24 MiB (34 slots) a fait tourner Flint sans crash. Le trim dynamique rend les slots froids par `MEM_DECOMMIT` quand la RAM depasse le plafond. Mesure faite sur un portable 32 Go ; une machine 16 Go n'a pas ete testee.

Rapport technique : [`SlabLLM_Technical_Report_v3.9_FR.pdf`](docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf) · [`SlabLLM_Technical_Report_v3.9_EN.pdf`](docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf).

### Limites connues et feuille de route

- **Flint prompt long, anomalie disque** : 3 runs ont donne `3.53`, `7.25` et `7.12 tok/s`. Le run lent a passe `11.5 s` en attente de lecture pendant le decode, contre environ `2.4 s` pour les autres. Cause pas encore identifiee.
- **Demarrage a froid sur prompt court** : prefill Qwen4 court `8.89 tok/s` contre `14.06 tok/s` stock ; TTFT LFM2.5 court `1.56 s` contre `0.96 s` stock.
- **NemoChonk 95B** : pas de reference stock, le modele depasse la RAM. Controles internes seulement (v3.8, chemin repack).
- **Bruit de mesure** : le modele dense de controle a varie de `-3.4 %` a `+3.8 %` entre deux runs identiques. Les ecarts plus petits ne sont pas significatifs.
- **Feuille de route historique (ère v3.9)** : `v3.9-b` (miss decode et prefill Qwen4, repack selectif des experts Q4_K chauds, noyaux bruts IQ2/IQ3) → `v4.0` hybride sur le portable Asus (16 Go RAM / 4 Go VRAM, non mesure) → `v1.0` production apres qualification multi-disques.

---

## Résultats mesurés (1 warmup + 5 répétitions, médiane ± IQR, Dell Latitude 5420 i7-1185G7 · 32 Go · 0 GPU)

<p align="center">
  <a href="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-benchmarks.svg"><img src="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-benchmarks.svg" width="100%" alt="Graphique des benchmarks mesurés SlabLLM" /></a>
</p>

| Modèle (`D:\AI`) | Mode / Politique RAM | Chargement | Prefill | Decode | NVMe (Mo/tok) | RAM PC totale | Détail vérifié |
|---|---|---:|---:|---:|---:|---:|---|
| *Réf. `llama.cpp b13559` (`Qwen3-30B`, 1 run)* | `-lm mmap` | `32,52 s` | `3.23 t/s` | `8.79 t/s` | *mmap OS* | **`98.0 %`** | Non borné (`REPACK=1`) |
| **Qwen3-Coder-30B-A3B** (`17.28 Go` MoE) | **`Adaptive+Grouped @ 70 %`** | **`0,61 s`** *(53×)* | **`4.40 ± 0.28 t/s`** | **`5.66 ± 1.14 t/s`** | **`32.4`** | **`61.3 %`** | **`96.9 %` hit** |
| **Qwen3-Coder-30B-A3B** (`17.28 Go` MoE) | `Adaptive @ 6 Go Low-RAM` | `0,61 s` | `4.61 ± 0.08 t/s` | `2.35 ± 0.05 t/s` | `451.5` | **`45.6 %`** | `66.9 %` sur SSD |
| **MiniCPM5-15B-A2.5B** (`8.49 Go` MoE) | `Adaptive @ 4 Go NVMe-First` | `0,70 s` | `2.78 ± 0.79 t/s` | `3.98 ± 1.31 t/s` | `183.6` | **`41.4 %`** | `78.2 %` hit · `55.4 %` SSD |
| **MiniCPM5-15B-A2.5B** (`8.49 Go` MoE) | `Adaptive @ 70 %` | `0,71 s` | `3.28 ± 0.35 t/s` | **`5.72 ± 0.15 t/s`** | `39.7` | **`47.6 %`** | **`95.0 %` hit** |
| **Nanbeige-4.3-33B** (`18.67 Go` **Dense**) | `PingPong @ 70 %` (std) | `8,78 s` | `1.30 ± 0.05 t/s` | `0.20 ± 0.01 t/s` | `7 818.8` | **`66.7 %`** | `29/52` RAM · `23` SSD |
| **Nanbeige-4.3-33B** (`18.67 Go` **Dense**) | **`PingPong + SpecK4 @ 70 %`** | `9,63 s` | `1.47 ± 0.18 t/s` | **`0.83 ± 0.04 t/s`** | **`1 365.4`** | **`66.2 %`** | **`12/12` sans perte (×4.15)** |
| **Muse-Glimmer-30B** (`14.61 Go` **Dense**) | `PingPong @ 70 %` (std) | `10,66 s` | `1.76 ± 0.04 t/s` | `0.79 ± 0.05 t/s` | `1 557.8` | **`69.3 %`** | `49/52` RAM · `3` SSD |
| **Muse-Glimmer-30B** (`14.61 Go` **Dense**) | **`PingPong + SpecK4 @ 70 %`** | `11,09 s` | `1.79 ± 0.10 t/s` | **`1.46 ± 0.03 t/s`** | **`155.8`** | **`69.2 %`** | **`12/12` sans perte (×1.85)** |

- **Sécurité thermique SSD mesurée** : Kingston `SNV3S1000G` est passé de `64 °C` → `68 °C` → **`53 °C`** (`Wear 0 %`) sur 54 runs complets ; la RAM est retombée à **`25.5 %`** à l'arrêt.
- **Preuve live OpenAI + Tool Call MCP ([`benchmarks/mcp_tool_call_proof.json`](benchmarks/mcp_tool_call_proof.json))** : sur `Qwen3-Coder-30B-A3B` (`17,28 Go`, `--max-sys-ram-pct 70`), `slab-core serve` a émis `unified_memory_health({})` (**`650,8 ms` de chargement**, **`6,31 tok/s` prefill**, **`67,8 %` RAM PC**), interrogé le vrai serveur local `Unified-Memory MCP` (`:8767`, `101/101` mémoires Qdrant, `1,18–1,21 ms` p50), puis rédigé le rapport final au tour 2 (**`95,6 %` cache hit**, **`49,77 Mo/tok` NVMe**, **`66,9 %` RAM PC**).

<p align="center">
</p>
<p align="center">
</p>

---

## Démarrage rapide

```bash
# Compiler en ~15 secondes (zéro crate externe)
cd crates/slab-core
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/slab-core self-test

# Lancer un serveur OpenAI + Tool Calling MCP à <= 70% RAM PC
./target/release/slab-core serve Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --port 1236 --max-sys-ram-pct 70 --threads 4
```

---


</details>

<details>
<summary>Versions précédentes et feuille de route</summary>

## Feuille de route vers 100 % des familles open-weight (`v1.1`)
- **`v1.0.0` (disponible)** : noyau Rust autonome 930 Ko (`qwen3moe`, `minicpm5_moe`, `llama`, `muse-glimmer` ; 9 quantifications `F32..Q6_K`), serveur OpenAI + Tool Calling, intégration native dans **SlabLLM Studio** (repli auto `llama.cpp` pour les autres architectures).
- **`v1.1.0` (en préparation)** : greffe directe de notre allocateur `SlabLLM` Direct-I/O + cache d'experts borné dans un backend **`ggml` / `llama.cpp` (MIT)** pour couvrir **100 % des familles open-weight** (`Qwen`, `Meta Llama`, `GPT-OSS`, `Kimi`, `Mistral`, `DeepSeek`, `LFM`, `GLM`, `Gemma`, `Inkling`, `Nemotron`, `Granite`, `Phi`, `Ernie`, `Laguna`, `MiniMax`) et **toutes les quantifications dont `MXFP4`**, sur Windows AVX-512 et macOS Metal.

---

<sub>Conception, vision système, orchestration et validation empirique : **Malik Belkacemi ([MlkBlk-IT](https://github.com/MlkBlk-IT))**, Montréal. Licence MIT.</sub>


</details>
