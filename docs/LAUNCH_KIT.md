# SlabLLM v1.0.0 — Ready-to-Publish Launch & Announcement Kit (historical — v1.0.0 `slab-core` era)

> Historical archive: these templates describe the archived `slab-core` v1.0.0 release. Current release: `v5.1.0` (see the repository README).

> **Honesty Rule:** Every single number below is directly measured on real hardware (`Dell Latitude 5420 · i7-1185G7 · 32 GB DDR4 · 0 GPU · Kingston SNV3S1000G NVMe`) and backed by `benchmarks/phase3_4models_5reps.json` (1 warmup + 5 measured repetitions, median ± IQR).

---

## 1. Hacker News — *Show HN*
**Title:** `Show HN: SlabLLM – 930 KB zero-OS-cache Direct-I/O NVMe LLM runtime for 0-GPU laptops (MIT)`

**Body:**
Hi HN,

I'm an IT student in Montréal working on a single 32 GB Dell Latitude 5420 (Intel i7-1185G7, AVX-512 VNNI, no dedicated GPU, `$0` budget).

Whenever I tried running 17–19 GB open-weight GGUF models (`Qwen3-Coder-30B-A3B`, `Nanbeige-33B`, `Muse-Glimmer-30B`) with standard `mmap`, Windows faulted the file into Standby RAM until total PC memory hit **98%**, freezing everything else, while cold load (`REPACK=1`) took **32.5 seconds**. Existing NVMe streaming runtimes (`gdsllm`, `llm_upper`, `ntransformer`) all require an NVIDIA CUDA GPU.

So I designed and built **SlabLLM** (orchestrated with AI coding agents and empirically verified on my own laptop) — a **930 KB, zero-dependency Rust runtime (MIT)** that:
- Uses **Direct-I/O** (`FILE_FLAG_NO_BUFFERING | OVERLAPPED` on Windows, `F_NOCACHE` on macOS, `O_DIRECT` on Linux) so **0 bytes enter the OS page cache**.
- Enforces a **live total-PC RAM ceiling** (`--max-sys-ram-pct 70`, always keeping ~30% free).
- Runs **hand-written AVX-512 VNNI (`_mm512_dpbusd_epi32`)** `Q4_K`/`Q6_K` kernels + adaptive LFU-Decay MoE expert caching + Block-Grouped Prefill.
- Handles **Dense models > RAM** via double-buffered Ping-Pong NVMe streaming + lossless Prompt-Lookup multi-token verification (`1` NVMe sweep verifies up to `5` tokens).
- Includes a loopback OpenAI `/v1/chat/completions` + `<tool_call>` MCP server.

**Measured results (1 warmup + 5 reps, median ± IQR, `threads=4`, `max_ctx=512`):**
- `Qwen3-Coder-30B-A3B` (`17.28 GB` MoE) @ `70%` PC RAM cap: **61.3% PC RAM** (vs **98%** on `llama.cpp b13559`), **0.61 s cold load** (vs `32.5 s`), **4.40 tok/s prefill** (vs `3.23 tok/s`), **5.66 tok/s decode** (max `6.78`, `96.9%` expert hit rate, `32.4 MB/tok` NVMe).
- `MiniCPM5-15B-A2.5B` (`8.49 GB` MoE): **3.98 tok/s** at `41.4%` PC RAM (`55%` on SSD), **5.72 tok/s** at `47.6%` PC RAM.
- `Nanbeige-33B` (`18.67 GB` Dense): **0.83 tok/s** (`×4.15` vs `0.20` std) with lossless SpecK4 (`12/12` accepted, `÷5.7` NVMe I/O) at **66.2% PC RAM**.
- `Muse-Glimmer-30B` (`14.61 GB` Dense): **0.79 tok/s** std / **1.46 tok/s** SpecK4 at **69.2% PC RAM**.
- Across all 54 consecutive runs, NVMe SMART cooled `64 °C → 53 °C` (`0%` wear) and RAM returned to `25.5%`.

**Honest limitations:** `v1.0` supports 4 model families natively (`qwen3moe`, `minicpm5_moe`, `llama`, `muse-glimmer`) and 9 quant formats. For `v1.1`, our plan is to graft the `SlabLLM` Direct-I/O bounded allocator into an upstream `ggml`/`llama.cpp` backend patch so all 60+ open-weight families and `MXFP4` get it automatically on Windows + macOS Metal.

Repo + reproducible benchmark script + Windows/macOS/Linux binaries: https://github.com/MlkBlk-IT/SlabLLM

Would love technical critique from systems & local-LLM folks!

---

## 2. Reddit — `r/LocalLLaMA`
**Title:** `I built SlabLLM (MIT, 930 KB): Direct-I/O NVMe + hard 70% PC RAM cap so 30B MoE & Dense models stop pushing 32 GB 0-GPU laptops to 98% RAM (5-rep benchmarks inside)`

*(Attach `assets/slabllm-benchmarks.svg` + `assets/proof-v510.svg` and paste the measured table + honest limitations + GitHub link `https://github.com/MlkBlk-IT/SlabLLM`.)*

---

## 3. LinkedIn (Bilingual FR / EN)
**Post:**
J'ai lancé **SlabLLM v1.0.0** (Open Source MIT) — un moteur d'inférence IA local de **930 Ko sans dépendance** pensé pour les ordinateurs portables **sans GPU dédié** (Windows AVX-512 · macOS Apple Silicon · Linux).

Le problème concret que je voulais régler sur mon portable 32 Go : lancer un modèle de 17–19 Go saturait la RAM Windows à **98 %** et prenait **32,5 secondes** à démarrer.

En contournant le cache disque Windows (`FILE_FLAG_NO_BUFFERING`), en plafonnant la RAM PC à **70 %** et en écrivant un cache d'experts MoE adaptatif + kernels matériels **AVX-512 VNNI** :
- **61,3 % RAM PC** au lieu de **98 %** sur `Qwen3-Coder-30B-A3B` (`17,28 Go`)
- **0,61 s** de chargement à froid (53× plus rapide que `llama.cpp` b13559 sur ma machine)
- **4,40 tok/s prefill** (+36 % vs `llama.cpp`) · **5,66 tok/s decode** (`96,9 %` cache hit, seulement `32,4 Mo/mot` lus sur le SSD)
- **4 modèles différents vérifiés (2 MoE + 2 Dense jusqu'à 18,67 Go)** sur 5 répétitions mesurées + serveur OpenAI & Tool Calling MCP intégré dans **AVX-512 Studio**.

Je suis étudiant en informatique à l'EMICA (Montréal) — transparent sur ma démarche de visionnaire / orchestrateur d'agents IA qui valide chaque résultat par des mesures réelles (`0 GPU`, `0 $` de budget).

Code, benchmarks JSON et binaires Windows/Mac/Linux : https://github.com/MlkBlk-IT/SlabLLM

#LocalAI #OpenSource #LLM #AVX512 #NVMe #SystemsEngineering #MontrealTech

---

## 4. X / Twitter Thread (4 Short Tweets)
1. Tired of 30B GGUF models pushing your 32 GB laptop to **98% RAM** and freezing Windows? I shipped **SlabLLM v1.0** (MIT, 930 KB, 0 deps): Zero-OS-Cache Direct-I/O NVMe streaming + hard 70% PC RAM ceiling for 0-GPU laptops. 🧵👇 `https://github.com/MlkBlk-IT/SlabLLM`
2. Measured on an Intel i7-1185G7 (32 GB, **0 GPU**, PCIe Gen3 NVMe, 5-rep median) on `Qwen3-Coder-30B-A3B` (17.28 GB):
   • PC RAM: **61.3%** vs **98%** (`llama.cpp mmap`)
   • Cold start: **0.61s** vs **32.5s** (53× faster)
   • Prefill: **4.40 tok/s** (+36% vs `llama.cpp`)
   • Decode: **5.66 tok/s** (96.9% expert cache hit, 32.4 MB/tok NVMe)
3. What about giant **Dense** models > RAM? `Nanbeige-33B` (18.67 GB) & `Muse-Glimmer-30B` (14.61 GB) run strictly under **69% PC RAM** via double-buffered Ping-Pong NVMe + lossless Prompt-Lookup multi-token verification (`12/12` accepted, ÷5.7 to ÷10 SSD I/O, up to **1.46 tok/s**).
4. Built-in OpenAI `/v1/chat/completions` + native `<tool_call>` MCP server, integrated inside **AVX-512 Studio**, with prebuilt Windows / macOS arm64 / Linux binaries on GitHub Releases. Next (`v1.1`): bringing SlabLLM Direct-I/O to all 60+ open-weight `ggml` families + `MXFP4`!
