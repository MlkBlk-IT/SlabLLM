# Third-Party Notices & Attributions

SlabLLM (`slab-core`) is written in pure Rust with **zero external crate dependencies**, using only the Rust standard library and native OS system APIs (Win32 `kernel32`/`psapi` on Windows, POSIX `fcntl`/`pread` on macOS & Linux).

## Referenced Open-Source Formats & Specifications
1. **GGUF Binary Format & GGML Quantization Layouts** (`ggml-org/llama.cpp`)
   - License: MIT License (Copyright (c) 2023-2026 The ggml authors)
   - Used for: GGUF v2/v3 header layout, `Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` block dequantization specifications, and upstream universal open-weight runtime integration (`slab-universal` release bundles).
   - Source: https://github.com/ggml-org/llama.cpp

2. **Prompt-Lookup Decoding (Lossless N-gram Speculative Verification)**
   - Reference: Apoorv Saxena (2023), *Prompt Lookup Decoding*.

3. **TEAL (Training-Free Activation Sparsity in Large Language Models)**
   - Reference: Liu et al. (2024), *Training-Free Activation Sparsity in Large Language Models*.

## Model Licenses
SlabLLM does not bundle or redistribute any AI model weights. Users remain responsible for complying with the license of each open-weight model they run locally (Apache-2.0, MIT, Llama Community License, Gemma Terms of Use, etc.).
