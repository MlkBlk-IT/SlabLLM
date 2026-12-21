#!/usr/bin/env python3
"""Reproducible 1-command community benchmark: official mmap vs Direct-I/O + live RAM guard.

Zero external dependencies (Python 3.9+ stdlib only). Works on Windows, macOS, and Linux.
Prints a ready-to-paste Markdown table for GitHub Discussions / r/LocalLLaMA.

Usage:
  python scripts/bench_vs_mmap.py --server /path/to/llama-server --model /path/to/model.gguf
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.request


def get_sys_ram_gb() -> tuple[float, float]:
    """Return (used_gb, total_gb) across Windows, macOS, and Linux using stdlib only."""
    sys_name = platform.system()
    gib = 1024.0 ** 3
    if sys_name == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        tot = ms.ullTotalPhys / gib
        used = (ms.ullTotalPhys - ms.ullAvailPhys) / gib
        return round(used, 2), round(tot, 2)
    if sys_name == "Linux" and os.path.exists("/proc/meminfo"):
        tot = avail = 0
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                parts = ln.split()
                if parts[0] == "MemTotal:":
                    tot = int(parts[1]) * 1024
                elif parts[0] == "MemAvailable:":
                    avail = int(parts[1]) * 1024
        return round((tot - avail) / gib, 2), round(tot / gib, 2)
    if sys_name == "Darwin":
        tot = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        vm = subprocess.check_output(["vm_stat"], text=True)
        free_pages = 0
        page_sz = 4096
        for ln in vm.splitlines():
            if "page size of" in ln:
                page_sz = int(ln.split("page size of")[1].split()[0])
            if ln.startswith(("Pages free:", "Pages inactive:")):
                free_pages += int(ln.split(":")[1].strip().rstrip("."))
        avail = free_pages * page_sz
        return round(max(tot - avail, 0) / gib, 2), round(tot / gib, 2)
    return 0.0, 0.0


def run_mode(server_bin: str, model_path: str, extra_args: list[str], port: int, reps: int, threads: int, ctx: int, prompt: str, max_tokens: int) -> dict:
    cmd = [
        server_bin, "--model", model_path, "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", str(ctx), "--threads", str(threads), "--threads-batch", str(threads),
        "--n-gpu-layers", "0", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--flash-attn", "on", "--no-repack", "--parallel", "1", "--metrics",
        *extra_args,
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError((proc.stderr.read() or "")[-500:])
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        load_s = round(time.perf_counter() - t0, 2)

        def one_call() -> dict:
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "cache_prompt": False,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            t1 = time.perf_counter()
            ttft = None
            timings = {}
            with urllib.request.urlopen(req, timeout=300) as r:
                for raw in r:
                    ln = raw.decode("utf-8", "ignore").strip()
                    if not ln.startswith("data: "):
                        continue
                    d = ln[6:].strip()
                    if d == "[DONE]":
                        break
                    ev = json.loads(d)
                    delta = (ev.get("choices") or [{}])[0].get("delta") or {}
                    if (delta.get("content") or delta.get("reasoning_content")) and ttft is None:
                        ttft = (time.perf_counter() - t1) * 1000.0
                    if ev.get("timings"):
                        timings = ev["timings"]
            used_gb, tot_gb = get_sys_ram_gb()
            return {
                "ttft_ms": round(ttft or 0.0, 1),
                "pp_tps": round(timings.get("prompt_per_second", 0.0), 2),
                "tg_tps": round(timings.get("predicted_per_second", 0.0), 2),
                "ram_gb": used_gb,
                "ram_pct": round((used_gb / tot_gb) * 100.0, 1) if tot_gb else 0.0,
            }

        one_call()  # warmup
        runs = [one_call() for _ in range(reps)]
        return {
            "load_s": load_s,
            "ttft_ms": round(statistics.median(r["ttft_ms"] for r in runs), 1),
            "pp_tps": round(statistics.median(r["pp_tps"] for r in runs), 2),
            "tg_tps": round(statistics.median(r["tg_tps"] for r in runs), 2),
            "ram_gb": round(statistics.median(r["ram_gb"] for r in runs), 2),
            "ram_pct": round(statistics.median(r["ram_pct"] for r in runs), 1),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except Exception:
            proc.kill()
        time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare llama.cpp mmap vs SlabLLM v1.1 Direct-I/O + RAM guard")
    ap.add_argument("--server", required=True, help="Path to llama-server binary")
    ap.add_argument("--model", required=True, help="Path to .gguf model")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cap-pct", type=int, default=85, help="--max-sys-ram-pct value (0 to test plain -lm dio)")
    ap.add_argument("--skip-mmap", action="store_true", help="Skip -lm mmap if model would freeze your OS RAM")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--prompt", default="Explain in two sentences why the sky appears blue.")
    args = ap.parse_args()

    _, tot_gb = get_sys_ram_gb()
    sz_gb = round(os.path.getsize(args.model) / (1024.0 ** 3), 2)
    help_out = subprocess.run([args.server, "--help"], capture_output=True, text=True).stdout
    has_patch = "--max-sys-ram-pct" in help_out

    results: list[tuple[str, dict]] = []
    if not args.skip_mmap:
        results.append(("`-lm mmap`", run_mode(args.server, args.model, ["--load-mode", "mmap"], 18201, args.reps, args.threads, args.ctx, args.prompt, args.max_tokens)))
    if has_patch and args.cap_pct > 0:
        results.append((f"`--max-sys-ram-pct {args.cap_pct}` (auto `dio`)", run_mode(args.server, args.model, ["--max-sys-ram-pct", str(args.cap_pct)], 18202, args.reps, args.threads, args.ctx, args.prompt, args.max_tokens)))
    else:
        results.append(("`-lm dio`", run_mode(args.server, args.model, ["--load-mode", "dio"], 18202, args.reps, args.threads, args.ctx, args.prompt, args.max_tokens)))

    print(f"\n### SlabLLM v1.1 Community Benchmark — `{os.path.basename(args.model)}` (`{sz_gb} GiB`)")
    print(f"- Host: `{platform.system()} {platform.release()}` · `{platform.machine()}` · Total RAM `{tot_gb} GiB` · `threads={args.threads}`, `ctx={args.ctx}`, `1 warmup + {args.reps} reps`\n")
    print("| Mode | Cold Load (s) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | System RAM |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, m in results:
        print(f"| {label} | `{m['load_s']}` | `{m['ttft_ms']}` | `{m['pp_tps']}` | `{m['tg_tps']}` | `{m['ram_gb']} GiB` (`{m['ram_pct']}%`) |")


if __name__ == "__main__":
    main()
