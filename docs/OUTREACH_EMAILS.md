> Historical archive — these outreach templates describe the `slab-core` v1.0.0 era. Current release: `v5.1.0`.
# SlabLLM — Personalized Outreach Email Drafts (historical — v1.0.0 era, review before sending)

> **IMPORTANT:** Do NOT send these emails until the `v1.0.0` GitHub Release binaries & screenshots are live on `https://github.com/MlkBlk-IT/SlabLLM/releases`. Review every recipient and send manually from your own Gmail (or connect the Gmail plugin in Antigravity Plugins Manager if you want these saved directly as Gmail Drafts).

---

## Email 1 — Intel Developer Relations / Edge & Client CPU AI Team
- **Suggested Channels:** Intel DevMesh / Intel AI PC Developer feedback / LinkedIn message to Intel Client AI / OpenVINO DevRel leads
- **Subject:** `Open-source AVX-512 VNNI + Direct-I/O NVMe LLM runtime running 30B models at 61% RAM on Tiger Lake (0 GPU)`

**Body:**
Hi [Name / Intel Client AI Team],

I'm Malik Belkacemi, an IT student in Montréal building local-first CPU AI infrastructure on a Dell Latitude 5420 (Intel Core i7-1185G7, 32 GB DDR4, 0 dedicated GPU).

Because standard `mmap` saturates 32 GB Windows laptops to 98% RAM on 17–19 GB GGUF models, I built and open-sourced **SlabLLM** (MIT, 930 KB standalone Rust binary):
- Native **AVX-512 VNNI** (`_mm512_dpbusd_epi32`) `Q4_K`/`Q6_K` kernels verified against scalar reference (`0.10%`/`0.23%` rel. error).
- Win32 `FILE_FLAG_NO_BUFFERING | OVERLAPPED` Direct-I/O with a live `<= 70%` total PC RAM guard (zero Windows Standby bloat).
- Measured 5-run median on `Qwen3-Coder-30B-A3B` (`17.28 GB`) on i7-1185G7: **61.3% PC RAM** (vs 98% `mmap`), **0.61 s cold start** (vs 32.5 s), **4.40 tok/s prefill** (+36% vs `llama.cpp b13559`), and **5.66 tok/s decode** (`96.9%` expert hit rate, `32.4 MB/tok` NVMe).

Repository, reproducible benchmarks, and Windows binaries:
https://github.com/MlkBlk-IT/SlabLLM

If your Client AI / Developer Relations team tests community CPU inference tools on Intel laptops, I would love any technical feedback — especially as I prepare `v1.1` to bring this Direct-I/O slab allocator into `ggml`/`llama.cpp` for all open-weight families.

Best regards,  
Malik Belkacemi (MlkBlk-IT)  
Montréal, Canada · https://github.com/MlkBlk-IT

---

## Email 2 — Framework Computer (Community / Linux & Windows Thin-and-Light Laptop Engineering)
- **Suggested Channels:** Framework Community Forum (`community.frame.work`) + Framework engineering/community email
- **Subject:** `SlabLLM (MIT): Running 30B MoE & Dense LLMs on 32 GB 0-GPU thin-and-light laptops without hitting 98% RAM`

**Body:**
Hi Framework Team,

Thin-and-light laptops without discrete GPUs (like Framework 13 / 32 GB configurations) usually choke when loading 17–19 GB open-weight models because OS `mmap` fills physical RAM to 98%.

I just open-sourced **SlabLLM v1.0** (MIT, Windows + Linux + macOS arm64): a 930 KB Direct-I/O NVMe + bounded-RAM LLM runtime that keeps total PC RAM under 70% while streaming cold MoE experts or Dense layers directly from the internal NVMe SSD.

On an older 4-core i7-1185G7 (32 GB, PCIe Gen3 NVMe), it runs `Qwen3-Coder-30B-A3B` (`17.28 GB`) at **61.3% PC RAM**, **0.61 s cold load**, and **5.66 tok/s** (5-run median), and also handles 18.67 GB Dense models (`Nanbeige-33B`) under 67% RAM. On newer AMD Ryzen AI / Intel Core Ultra Framework laptops with PCIe Gen4 NVMe and wider AVX-512, it should scale even further.

Repo & reproducible benchmarks: https://github.com/MlkBlk-IT/SlabLLM

Would love for your community or engineering team to try it on a Framework 13 and share measurements!

Best,  
Malik Belkacemi (MlkBlk-IT) · https://github.com/MlkBlk-IT

---

## Email 3 — Hugging Face Open-Source Ecosystem / Local Inference Community
- **Suggested Channels:** Hugging Face Community Post + `ggml-org/llama.cpp` GitHub Discussions (respectful benchmark share!)
- **Subject:** `Empirical Windows Direct-I/O NVMe + Bounded-RAM MoE/Dense Results (61% PC RAM vs 98% mmap, 0.61s load)`

**Body:**
Hello Hugging Face / Local Inference Team,

I've been researching how to make 15–33B open-weight GGUF models practical on everyday 32 GB 0-GPU laptops without freezing the host OS.

I just released **SlabLLM v1.0** (MIT): a minimal 930 KB zero-dependency Rust reference runtime proving Direct-I/O (`FILE_FLAG_NO_BUFFERING` / `F_NOCACHE` / `O_DIRECT`) + live 70% PC RAM admission + Block-Grouped MoE Prefill + Lossless Prompt-Lookup verification on Dense models.

Key 5-run median findings on `i7-1185G7` (32 GB, 0 GPU, Kingston PCIe Gen3 NVMe):
- `Qwen3-Coder-30B-A3B` (`17.28 GB`): **61.3% PC RAM** (vs 98% `mmap`), **0.61 s load**, **4.40 tok/s prefill**, **5.66 tok/s decode** (`96.9%` router hit rate, `32.4 MB/tok` NVMe).
- `MiniCPM5-15B-A2.5B` (`8.49 GB`): **5.72 tok/s** @ `47.6%` PC RAM (`3.98 tok/s` at 4 GB low-RAM cap).
- `Nanbeige-33B` (`18.67 GB` Dense) & `Muse-Glimmer-30B` (`14.61 GB` Dense): strictly `< 70%` PC RAM with `12/12` lossless speculative acceptance (`÷5.7` to `÷10` NVMe I/O per token).

Next step (`v1.1`) is porting this Direct-I/O slab & MoE expert cache design to `ggml`/`llama.cpp` so every open-weight family on Hugging Face (including `MXFP4`) benefits automatically.

Full raw JSON benchmarks & source: https://github.com/MlkBlk-IT/SlabLLM

Feedback and PRs welcome!  
Malik Belkacemi (MlkBlk-IT) · Montréal