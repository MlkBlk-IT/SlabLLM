# RFC — Live OS Physical RAM Guard (`--max-sys-ram-pct`) & macOS `F_NOCACHE` Direct-I/O for `llama.cpp`

- **Target upstream**: `ggml-org/llama.cpp` (`src/llama-mmap.cpp`, `common/common.{h,cpp}`, `common/arg.cpp`)
- **Patch file**: [`patches/slabllm-v1.1-directio-ramcap.patch`](../patches/slabllm-v1.1-directio-ramcap.patch) (**`4 files changed, 142 insertions(+), 1 deletion(-)`**)
- **License**: MIT (matches upstream `llama.cpp`)

---

## 1. Motivation (Measured on 32 GB CPU-Only Windows Laptop, 0 GPU)

On 16–32 GB everyday laptops without a dedicated GPU, default `LLAMA_LOAD_MODE_AUTO` resolves to `mmap`. Loading a **17.28 GiB** model (`Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`) silently fills the OS page / Standby cache on top of existing desktop apps:

| Configuration (`Qwen3-Coder-30B-A3B`, `17.28 GiB`, `ctx 2048`, `4T`, `i7-1185G7`, `31.39 GiB` RAM, `0 GPU`) | Peak System RAM | Load Time | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|
| Default `mmap` (measured via LM Studio CPU-only, `--gpu off`) | **`31.19 GiB` (`99.4%` — 200 MB free!)** | `32.26 s` | — | `11.66` |
| Official `llama-server b13560 -lm dio --no-repack` (`q8_0` KV) | **`26.03 GiB` (`82.9%`)** | **`14.60 s`** (`2.2×`) | **`34.33`** | **`13.09`** (`+12%`) |
| Patched `llama-server --max-sys-ram-pct 85` (`load_mode=auto` → auto-`dio`) | **`26.95 GiB` (`85.8%`)** | **`15.64 s`** (`2.1×`) | `20.05` | **`12.16`** |
| `slab-core v1.0.0` (bounded NVMe MoE slab, `--max-sys-ram-pct 70`) | **`~18.5 GiB` (`59.0%`)** | **`0.60 s`** (`53×`) | `2.92` | `4.03` |

Most desktop users never pass `-lm dio --no-repack` manually — and on **macOS Apple Silicon**, `-lm dio` currently falls back silently to buffered OS page cache because `src/llama-mmap.cpp` only implements `_WIN32` (`FILE_FLAG_NO_BUFFERING`) and `__linux__` (`O_DIRECT`).

---

## 2. Summary of the 142-Line Patch

1. **`src/llama-mmap.cpp` (`+12` lines)** — enables unbuffered reads on macOS (`__APPLE__`) via `fcntl(fileno(fp), F_NOCACHE, 1)` when `use_direct_io` is requested on `"rb"` handles, matching existing `_WIN32` and `__linux__` semantics.
2. **`common/common.h` & `common/arg.cpp` (`+20` lines)** — adds two opt-in CLI flags (default `0` / `false`, **zero change to default behavior**):
   - `--max-sys-ram-pct PCT` (`env: LLAMA_ARG_MAX_SYS_RAM_PCT`, `0` = disabled, `20..98`).
   - `--max-sys-ram-strict` (`env: LLAMA_ARG_MAX_SYS_RAM_STRICT`, fail fast cleanly instead of risking OS freeze/OOM).
3. **`common/common.cpp` (`+111/-1` lines)** — inside `common_init_result::common_init_result` (shared by `llama-server`, `llama-cli`, `llama-completion`, etc.):
   - Queries live physical OS memory (`GlobalMemoryStatusEx` on Windows, `sysctl hw.memsize` + `host_statistics64` on macOS, `/proc/meminfo` on Linux).
   - Sums all split GGUF shard sizes (`params.model.get_paths()`).
   - When `load_mode == LLAMA_LOAD_MODE_AUTO` and projected OS RAM approaches `--max-sys-ram-pct` (`> cap - 5%`), **automatically switches `load_mode` to `LLAMA_LOAD_MODE_DIRECT_IO` (`dio`)** before opening files.
   - Emits transparent pre-load & post-load OS RAM telemetry (`slab-ram-guard: ...`), or returns cleanly with `model == nullptr` in `0.06 s` (exit code `1`, verified no crash in `server-context.cpp`) when `--max-sys-ram-strict` is set and projected usage exceeds the cap.

---

## 3. Apply & Test Locally in 3 Commands

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git apply /path/to/SlabLLM/patches/slabllm-v1.1-directio-ramcap.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build --target llama-server llama-cli -j

# Auto-switches to DirectIO and enforces live RAM guard across all 60+ ggml model families:
./build/bin/llama-server -m model.gguf --max-sys-ram-pct 80 --no-repack -ctk q8_0 -ctv q8_0
```

Run the zero-dependency benchmark harness and paste your table:

```bash
python scripts/bench_vs_mmap.py --server ./build/bin/llama-server --model /path/to/model.gguf --cap-pct 80
```
