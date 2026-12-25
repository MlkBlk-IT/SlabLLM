import ctypes as C, ctypes.wintypes as W, json, subprocess, sys, time, threading, urllib.request, hashlib, glob, os, re
ROOT = r"D:\SlabLLM\benchmarks\duel_v251"
BIN = {"base": r"D:\AVX512-Studio\engine\llama-server.exe", "slab_off": ROOT + r"\bin\slabllm-server.exe", "slab_on": ROOT + r"\bin\slabllm-server.exe"}
MODELS = {"gptoss": "gpt-oss-20b", "lfm24": "LFM2.5-24B", "foundation": "Foundation-Sec-8B", "minicpm": "MiniCPM5", "qwen4": "Qwen4-35B-A3B-UD-IQ2_M-00001"}
PORT, NPRED, REPS = 8899, 192, 2
COMMON = "-c 4096 -t 4 -tb 4 -b 512 -ub 256 -np 1 --cpu-mask 0x55 --cpu-strict 1 --poll 10 --prio 0 -fa on -ctk q8_0 -ctv q8_0".split()
EXTRA = {"base": [], "slab_off": ["--slab-moe-mb", "0"], "slab_on": ["--slab-moe-mb", "-1", "--max-sys-ram-pct", "75"]}
TOPICS = ["how TCP congestion control works", "how a filesystem journal recovers after a crash"]

class MS(C.Structure):
    _fields_ = [("n", W.DWORD), ("load", W.DWORD)] + [(x, C.c_ulonglong) for x in "tp ap tpf apf tv av ave".split()]
class PMC(C.Structure):
    _fields_ = [("cb", W.DWORD), ("pf", W.DWORD)] + [(x, C.c_size_t) for x in "peakws ws a b c d pagefile peakpagefile".split()]
class IOC(C.Structure):
    _fields_ = [(x, C.c_ulonglong) for x in "ro wo oo rb wb ob".split()]
k = C.WinDLL("kernel32")
def mem():
    m = MS(); m.n = C.sizeof(m); k.GlobalMemoryStatusEx(C.byref(m)); return m
def proc_stats(p):
    h = W.HANDLE(int(p._handle)); m = PMC(); m.cb = C.sizeof(m); i = IOC()
    k.K32GetProcessMemoryInfo(h, C.byref(m), m.cb); k.GetProcessIoCounters(h, C.byref(i))
    return m.peakws / 2**30, i.rb / 2**30, m.pf

def http(path, body=None, timeout=900):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f: return json.load(f)

def run(mkey, path, arm, rep):
    log = f"{ROOT}\\logs\\{mkey}_{arm}_{rep}.log"
    env = {e: v for e, v in os.environ.items() if not e.startswith(("SLABLLM_", "LLAMA_ARG_"))}
    res = {"model": mkey, "arm": arm, "rep": rep, "ram_before_pct": mem().load}
    peak = [0, 1e9]; stop = threading.Event()
    with open(log, "w") as lf:
        t0 = time.time()
        p = subprocess.Popen([BIN[arm], "-m", path, "--host", "127.0.0.1", "--port", str(PORT)] + COMMON + EXTRA[arm], stdout=lf, stderr=lf, env=env)
        def watch():
            while not stop.wait(0.5):
                m = mem(); peak[0] = max(peak[0], m.load); peak[1] = min(peak[1], m.ap / 2**30)
                if m.ap < 0.7 * 2**30: res["error"] = "killed: RAM guard"; p.kill()
        threading.Thread(target=watch, daemon=True).start()
        try:
            while True:
                if p.poll() is not None: raise RuntimeError(f"exit {p.returncode}")
                if time.time() - t0 > 600: raise RuntimeError("load timeout")
                try:
                    if http("/health", timeout=2).get("status") == "ok": break
                except Exception: time.sleep(0.25)
            res["load_s"] = round(time.time() - t0, 2)
            res["req"] = []
            for n, topic in enumerate(TOPICS):
                prompt = f"Document {n}. " + " ".join(f"Point {i}: explain {topic}, aspect number {i}, with one concrete example." for i in range(1, 29)) + "\nDetailed answer:"
                io0 = proc_stats(p); t1 = time.time()
                r = http("/completion", {"prompt": prompt, "n_predict": NPRED, "temperature": 0, "seed": 1, "ignore_eos": True, "cache_prompt": False})
                io1 = proc_stats(p); t = r["timings"]
                res["req"].append({"prompt_n": t["prompt_n"], "pp": round(t["prompt_per_second"], 2), "pred_n": t["predicted_n"], "tg": round(t["predicted_per_second"], 2),
                                   "wall_s": round(time.time() - t1, 1), "read_gb": round(io1[1] - io0[1], 2), "pagefaults": io1[2] - io0[2], "text_md5": hashlib.md5(r["content"].encode()).hexdigest()[:8]})
            if arm == "slab_on":
                try: res["slab_stats"] = http("/slab/stats", timeout=10)
                except Exception as e: res["slab_stats"] = str(e)
        except Exception as e:
            res.setdefault("error", str(e)[:200])
        finally:
            res["peak_ws_gb"], res["total_read_gb"] = [round(x, 2) for x in proc_stats(p)[:2]]
            stop.set(); p.kill(); p.wait()
    res["peak_sys_ram_pct"], res["min_avail_gb"] = peak[0], round(peak[1], 2)
    res["sysinfo"] = next((l.strip()[-400:] for l in open(log, errors="ignore") if "AVX" in l and "=" in l), None)
    return res

if __name__ == "__main__":
    mkey = sys.argv[1]; arms = ["base", "slab_off", "slab_on"]
    path = next(f for f in glob.glob(r"D:\AI\**\*.gguf", recursive=True) if MODELS[mkey].lower() in os.path.basename(f).lower())
    os.makedirs(ROOT + r"\logs", exist_ok=True)
    for rep in range(REPS):
        for arm in (arms if rep % 2 == 0 else arms[::-1]):
            res = run(mkey, path, arm, rep)
            with open(ROOT + r"\results.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
            print(arm, rep, "err=" + res["error"] if "error" in res else f"load={res['load_s']} ram={res['peak_sys_ram_pct']} " + " ".join(f"pp={q['pp']} tg={q['tg']} rd={q['read_gb']}" for q in res["req"]), flush=True)
            time.sleep(8)
