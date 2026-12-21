<div align="center">

<img src="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-hero.svg" width="100%" alt="SlabLLM v1.0 — Moteur LLM CPU Direct-I/O NVMe à RAM Bornée" />

<br/>

**[English](README.md) · [Français](README.fr.md) · [Patch & RFC `llama.cpp` (`v1.1.0`)](docs/RFC_LLAMA_CPP_UPSTREAM.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks JSON](benchmarks/phase3_4models_5reps.json) · [Téléchargements](https://github.com/MlkBlk-IT/SlabLLM/releases)**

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
- **Intègre un serveur local OpenAI + Tool Calling MCP (`slab-core serve`)**, connecté nativement à **[AVX-512 Studio](https://github.com/MlkBlk-IT/AVX512-Studio)** et au bus **[Smart MCP Router + Unified Memory](https://github.com/MlkBlk-IT/unified-agent-env)**.

---

## Résultats mesurés (1 warmup + 5 répétitions, médiane ± IQR, Dell Latitude 5420 i7-1185G7 · 32 Go · 0 GPU)

<p align="center">
  <img src="https://raw.githubusercontent.com/MlkBlk-IT/SlabLLM/main/assets/slabllm-benchmarks.svg" width="100%" alt="Graphique des benchmarks mesurés SlabLLM" />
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
- **Preuve live OpenAI + Tool Call MCP ([`benchmarks/mcp_tool_call_proof.json`](benchmarks/mcp_tool_call_proof.json))** : sur `Qwen3-Coder-30B-A3B` (`17,28 Go`, `--max-sys-ram-pct 70`), `slab-core serve` a émis `unified_memory_health({})` (**`650,8 ms` de chargement**, **`6,31 tok/s` prefill**, **`67,8 %` RAM PC**), interrogé le vrai serveur local `Unified-Memory MCP` (`:8767`, `101/101` mémoires Qdrant, `1,21 ms` p50), puis rédigé le rapport final au tour 2 (**`95,6 %` cache hit**, **`49,77 Mo/tok` NVMe**, **`66,9 %` RAM PC**).

<p align="center">
  <img src="screenshots/01-slabllm-live-ram-and-mcp.png" width="49%" alt="Preuve live SlabLLM 17,28 Go RAM <= 70% et Tool Call MCP" />
  <img src="screenshots/02-avx512-studio-slabllm-engine.png" width="49%" alt="Intégration native de SlabLLM dans AVX-512 Studio" />
</p>
<p align="center">
  <img src="screenshots/03-avx512-studio-models.png" width="82%" alt="Bibliothèque GGUF locale d'AVX-512 Studio avec les 4 modèles MoE et Dense mesurés" />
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

## Feuille de route vers 100 % des familles open-weight (`v1.1`)
- **`v1.0.0` (disponible)** : noyau Rust autonome 930 Ko (`qwen3moe`, `minicpm5_moe`, `llama`, `muse-glimmer` ; 9 quantifications `F32..Q6_K`), serveur OpenAI + Tool Calling, intégration native dans **AVX-512 Studio** (repli auto `llama.cpp` pour les autres architectures).
- **`v1.1.0` (en préparation)** : greffe directe de notre allocateur `SlabLLM` Direct-I/O + cache d'experts borné dans un backend **`ggml` / `llama.cpp` (MIT)** pour couvrir **100 % des familles open-weight** (`Qwen`, `Meta Llama`, `GPT-OSS`, `Kimi`, `Mistral`, `DeepSeek`, `LFM`, `GLM`, `Gemma`, `Inkling`, `Nemotron`, `Granite`, `Phi`, `Ernie`, `Laguna`, `MiniMax`) et **toutes les quantifications dont `MXFP4`**, sur Windows AVX-512 et macOS Metal.

---

<sub>Conception, vision système, orchestration et validation empirique : **Malik Belkacemi ([MlkBlk-IT](https://github.com/MlkBlk-IT))**, Montréal. Licence MIT.</sub>
