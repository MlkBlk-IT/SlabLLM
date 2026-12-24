# SlabLLM

![SlabLLM hero](assets/brand-hero.svg)

[![GitHub stars](https://img.shields.io/github/stars/MlkBlk-IT/SlabLLM?style=flat-square&label=stars)](https://img.shields.io/github/stars/MlkBlk-IT/SlabLLM)
[![Version](https://img.shields.io/github/v/tag/MlkBlk-IT/SlabLLM?style=flat-square&label=version)](https://img.shields.io/github/v/tag/MlkBlk-IT/SlabLLM)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](https://img.shields.io/badge/license-MIT-blue)
[![Workflow status](https://img.shields.io/github/actions/workflow/status/MlkBlk-IT/SlabLLM/ci.yml?branch=main&style=flat-square)](https://img.shields.io/github/actions/workflow/status/MlkBlk-IT/SlabLLM/ci.yml)
[![Platform](https://img.shields.io/badge/platform-Rust%20%C2%B7%20Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-teal?style=flat-square)](https://img.shields.io/badge/platform-Rust%20%C2%B7%20Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-teal)

[Français](README.fr.md)

> A bounded-memory CPU inference runtime using direct-I/O model reads on Windows, macOS and Linux.

## Architecture

![Architecture overview](assets/architecture.svg)

## Verified metrics

| Measure | Verified record |
|---|---|
| NVMe pooled direct reads | 1,258 to 2,630 MB/s (+109%); IoRing opt-in |
| Public release tag | v2.0.0; local v4.1 compile claim is not aligned to a public tag |
| Clean post-download MoE benchmark | Pending |
| SlabStudio Portable | v6.4.0; 1,075 SHA-256 checksums recorded |
| Qwen3.8-Flash-Next 177B | Five runs recorded; 8.26 s cold load; 2.28–2.90 pp t/s; 1.31–1.42 generation t/s |
| Qwen memory observations | 46.10–57.23% hit; peak sampled RAM 74.97%; 0.00 ms repack; raw counter 0 |
| NVMe write measurement | Physical NVMe write delta not measured |

Evidence is dated 2026-12-24 where stated. Physical NVMe write delta for the Qwen benchmark was not measured.

## Quick start

```sh
git clone https://github.com/MlkBlk-IT/SlabLLM.git
cd SlabLLM
```

Use the platform-specific setup and run instructions in the project files. No installation command is implied by this overview.

## Ecosystem

[MlkBlk-IT](https://github.com/MlkBlk-IT/MlkBlk-IT) · [AVX512-Studio](https://github.com/MlkBlk-IT/AVX512-Studio) · [Smart-MCP-Router](https://github.com/MlkBlk-IT/Smart-MCP-Router) · [Unified-Memory-MCP](https://github.com/MlkBlk-IT/Unified-Memory-MCP) · [unified-agent-env](https://github.com/MlkBlk-IT/unified-agent-env)

## License

MIT. See [LICENSE](LICENSE).
