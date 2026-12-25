# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 5.1.x (current: 5.1.0) | Yes |
| < 5.1 | No |

## Reporting a vulnerability

Report privately through GitHub Security Advisories:
https://github.com/MlkBlk-IT/SlabLLM/security/advisories/new

Do not open a public issue for a security problem. Solo-maintained project:
acknowledgement is best-effort (usually within 72 hours), no bug bounty.

## Design properties

- **Local-only inference.** The engine and the OpenAI/MCP server bind
  `127.0.0.1` (default port 1236). No telemetry, no author-controlled endpoint.
- **Read-only NVMe access.** MoE expert slabs are streamed from unmodified GGUF
  files with read-only Direct I/O; the engine never rewrites your model files.
- **Bounded RAM.** A hard system-RAM cap (75 % by default) is enforced around
  the slab cache; allocations above the cap are refused, not swapped.

## Release verification — Christmas Mega Release 2026 (single all-in-one ZIP)

| Check | Result |
|---|---|
| File | `SlabStack-Christmas-2026-Windows-Portable.zip` — 111.94 MiB, 1,283 files |
| SHA-256 | `7DA006EA276D1FD7A66376F000B75FDA39B5E6058B042536DB29A1B010074649` |
| Windows Defender | 0 threats found (engine 4.18.26110.10, signatures 1.467.173.0, 2026-12-25) |
| VirusTotal | **2 / 64** — 62/64 clean, 0 major AV detection; two minor heuristics typical of unsigned PyInstaller binaries |
| VirusTotal report | https://www.virustotal.com/gui/file/7da006ea276d1fd7a66376f000b75fda39b5e6058b042536db29a1b010074649 |

VirusTotal Code Insights (verbatim):

> Code analysis reveals no malicious logic, credential exfiltration, backdoor payloads, or unauthorized remote execution. Security features such as DPAPI secret storage, DLP prompt sanitization, SSRF validation for webhooks, and local process management are implemented as intended.

Full report: [SECURITY_SCAN_REPORT.md](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SECURITY_SCAN_REPORT.md) ·
Hashes: [SHA256SUMS_CHRISTMAS_2026.txt](https://github.com/MlkBlk-IT/SlabLLM/releases/download/v5.1.0-christmas/SHA256SUMS_CHRISTMAS_2026.txt)

## In scope

- Memory-safety bugs in the slab cache or GGUF parser reachable from a
  downloaded model file.
- Path traversal in model path handling, or a crash that writes outside the
  cache directory.
- Authentication bypass or DNS-rebinding exposure of the local server.
- Any network call the engine makes on its own.

## Out of scope

- Models you download from third parties.
- Vulnerabilities in `llama.cpp` / `ggml` upstream (report those upstream).
- Anyone with local access to your user profile.
