# Independent Verification

This page helps a second person verify a SlabLLM release and reproduce a
benchmark on different hardware. It is written for peer review: plain steps,
raw fields, failures included.

The verifier script never extracts or executes bundle content and never uses
the network. It checks hashes and zip metadata only.

## Release checklist

1. Download the release zip and the published SHA256 value from the release
   page or mirror. Keep the original filename.
2. Run the verifier before opening any executable:

   ```bash
   python scripts/verify_release.py SlabStack-Christmas-2026-Windows-Portable.zip \
     --expected-sha256 7da006ea276d1fd7a66376f000b75fda39b5e6058b042536db29a1b010074649
   ```

3. Record the result exactly as printed: zip size, zip SHA256, entry count,
   file count, uncompressed bytes, duplicate entries, unsafe entries,
   symlink entries, and executable inventory counts.
4. If source hashes are published, verify them against a clean source folder:

   ```bash
   python scripts/verify_release.py SlabStack-Christmas-2026-Windows-Portable.zip \
     --sha256sums SHA256SUMS_SOURCE.txt \
     --source-dir source \
     --json > verification-report.json
   ```

5. Treat any failure as a stop sign. Do not extract or run the bundle until
   the mismatch is explained. A hash mismatch can mean a partial download, a
   changed mirror file, or a wrong published value.
6. Note unsigned binaries plainly. Checksums prove the file matches the
   published file. They do not prove who built it. Signed binaries or a
   reproducible build would close that trust gap.
7. Run the bundle only in a disposable VM or sandbox first, with no
   credentials, no client data, and network activity recorded.
8. Publish the verification report with hardware, operating system, date,
   release name, and whether the run passed or failed.

## What the script checks

- Zip SHA256 against an expected value, when provided
- Zip size in bytes
- Entry count, file count, and directory count
- Uncompressed bytes and compressed entry bytes
- Duplicate entry names
- Absolute paths and `..` path traversal entries
- Symlink entries, when zip metadata marks them
- Executable inventory counts for `.exe`, `.dll`, `.bat`, `.cmd`, `.ps1`,
  `.sh`, `.com`, `.msi`, `.so`, and `.dylib`
- Unix executable bit count, when zip metadata carries it
- SHA256SUMS entries against a source directory, or against the zip itself
  when an entry name matches the zip filename

Exit code `0` means every requested check passed. Any nonzero exit code means
at least one check failed or could not be completed.

## Second machine reproduction template

Copy this block into an issue, pull request, or benchmark report. Fill every
field. Write `not measured` instead of guessing.

```markdown
## Reproduction report

- Reporter:
- Date:
- Release name and version:
- Release zip filename:
- Release zip SHA256:
- Verification script result: PASS or FAIL
- Source commit:
- Operating system and build:
- Machine model:
- CPU model and core count:
- CPU instruction sets used: AVX2, AVX-512, other
- RAM total GiB:
- GPU: none, model, VRAM GiB
- Storage model, interface, free space GiB:
- Power mode: plugged in or battery
- Background load notes:
- Model name:
- Model file name:
- Model file size GiB:
- Model SHA256:
- Quantization:
- Context size:
- Threads:
- Batch and micro batch:
- Temperature:
- Seed:
- Prompt text or prompt file hash:
- Warmup runs:
- Measured runs:
- Cache state per run: cold, warm, mixed
- Slab cache size MiB:
- RAM ceiling percent:
- Load time seconds:
- Time to first token seconds:
- Prefill tokens and tokens per second:
- Decode tokens and tokens per second:
- Peak system RAM percent and GiB:
- Peak process RSS GiB:
- NVMe bytes read:
- NVMe read MiB per second, average and peak:
- Cache hit rate:
- Output correctness check:
- Crashes, OOM events, freezes:
- Errors or warnings:
- Raw log or JSON file:
- Notes and failures:
```

## Benchmark schema fields

Every benchmark row should carry enough fields for another person to repeat
the run and compare fairly.

| Field | Meaning |
| --- | --- |
| `release_version` | SlabLLM version tested |
| `source_commit` | Exact source commit, when known |
| `machine_model` | Computer model |
| `cpu_model` | CPU model |
| `cpu_cores_threads` | Physical cores and hardware threads |
| `instruction_sets` | AVX2, AVX-512, VNNI, or other paths used |
| `ram_total_gib` | Installed RAM |
| `gpu` | GPU model and VRAM, or none |
| `storage_model` | NVMe or SSD model |
| `os_name_build` | Operating system and build |
| `model_name` | Model family and size |
| `model_file` | Exact GGUF filename |
| `model_size_gib` | Model file size |
| `model_sha256` | Model file hash |
| `quantization` | Quantization label |
| `context_size` | Context tokens |
| `threads` | Inference threads |
| `batch_size` | Prompt batch size |
| `micro_batch_size` | Micro batch size, when used |
| `temperature` | Sampling temperature |
| `seed` | Random seed |
| `prompt_sha256` | Hash of exact prompt text |
| `warmup_runs` | Warmup count before measured runs |
| `measured_runs` | Measured run count |
| `cache_state` | Cold, warm, or mixed per run |
| `slab_cache_mib` | Slab cache budget |
| `ram_ceiling_percent` | Configured RAM ceiling |
| `load_seconds` | Model load time |
| `time_to_first_token_seconds` | First token latency |
| `prefill_tokens` | Prompt tokens processed |
| `prefill_tokens_per_second` | Prefill speed, with formula stated |
| `decode_tokens` | Generated tokens |
| `decode_tokens_per_second` | Decode speed, with formula stated |
| `peak_system_ram_percent` | Peak whole system RAM use |
| `peak_system_ram_gib` | Peak whole system RAM in GiB |
| `peak_process_rss_gib` | Peak process resident memory |
| `ram_sampler_method` | Tool, interval, and source of RAM values |
| `nvme_bytes_read` | Bytes read from storage during run |
| `nvme_read_mib_per_second` | Average and peak storage read rate |
| `cache_hit_rate` | Expert cache hit rate and counter definition |
| `output_check` | Exact match, rubric score, or human read |
| `crash_count` | Crashes during run |
| `oom_count` | Out of memory events |
| `duration_seconds` | Whole run duration |
| `raw_data_file` | JSON or log file carrying raw samples |
| `failures` | Every failed check, kept in the report |

## Reporting rule

Keep failed rows in the table. A strict score such as 14 of 21 is more
trustworthy when the seven failures stay visible with reasons. Reproducibility
outside the original machine is the goal.
