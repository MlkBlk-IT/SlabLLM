# Technical introduction — SlabLLM / SlabStudio

Malik Belkacemi · MlkBlk-IT · Montréal, Canada

Dear Research and Engineering Teams,

I am an IT student seeking technical review of SlabLLM, a local inference project integrated into SlabStudio. My goal is to study how unmodified GGUF mixture-of-experts models in the 40B–95B range can run on ordinary laptops with limited RAM and no dedicated GPU. The design targets a system RAM ceiling of 75% and seeks to avoid disruptive paging. The recorded runs do not establish a universal ceiling or prove zero paging.

I moved from restaurant work as a chef and manager into IT. I am pursuing the DEP in computer support (5229) at EMICA in Montréal, with an internship planned for August–October 2027. I have led the project independently with a reported zero-dollar project budget, using AI coding agents under my architectural direction and reviewing their work against tests. These background details are my own account.

The local v3.9 record on a Dell Latitude 5420, i7-1185G7, 32 GB RAM, CPU only, reports Flint short-prompt decode at 8.879 tokens/s. Its long-prompt runs ranged from 3.532 to 7.250 tokens/s. NemoChonk 95B reached 3.203 tokens/s on a 128-token supplementary run, with 72.16% peak system RAM and no stock reference. On Qwen4, v3.9 remained 5.4% and 0.7% below stock decode for short and long prompts.

I invite teams at Google DeepMind, Microsoft Research, Amazon Science and university laboratories, as well as llama.cpp contributors, to examine the protocol and results.

On a Dell Latitude 5420 (32 GB, CPU only), SlabStudio generated on 3/3 models; LM Studio, Jan and Unsloth Desktop each generated on 1/3. SlabStudio peaked at 71.64% system RAM on Flint. On the medium LFM2.5 prompt, decode was 25.215 tokens/s for SlabStudio, 22.582 for Jan, 21.643 for Unsloth and 20.075 for LM Studio. LM Studio used a client estimate and AVX2; the others used AVX-512, with Jan and Unsloth loading the icelake CPU DLL. Each cell had one pass.

The progress log lists SlabStudio-Portable at 192.8 MiB excluding data and logs. The local bundle totals 202,408,411 bytes including them. Six bilingual PDFs cover the technical report and both comparisons. INDEX.md inventories their filenames and hashes.

I welcome technical peer review, constructive criticism and independent reproduction on other machines. I would also value mentorship, collaboration or an internship or research opportunity with a research or engineering group, including university laboratories and the llama.cpp community.

Thank you for considering this work.

Malik Belkacemi  
MlkBlk-IT · Montréal, Canada

Evidence and limitations are linked in [Methodology](METHODOLOGY.md) and [Limitations and reproducibility](LIMITATIONS_AND_REPRODUCIBILITY.md). Results are from bench_v39_6models.json, bench_v39_complement.json and lmstudio_vs_slabstudio.json in the local v39 benchmark directory.
