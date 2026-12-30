#!/usr/bin/env python3
"""Unified-memory paging-cliff sweep runner (Thor, experiment #5).

Baseline "free at start" = MemAvailable from /proc/meminfo at sweep start.
Sizes = min(ratio * base, 60 GiB) per the experiment safety cap.
Safety: before every sweep allocation, abort the step if MemAvailable < 8 GiB.
Writes results/results.jsonl + results/results.csv + logs/<tag>.log.
"""
import argparse, csv, json, os, re, subprocess, sys, time, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "paging_cliff")
RES = os.path.join(HERE, "results")
LOGS = os.path.join(HERE, "logs")
CAP_BYTES = 60 * 1024**3
MIN_AVAIL_KB = 8 * 1024 * 1024  # 8 GiB
RATIOS = [0.5, 1.0, 1.25, 1.5, 2.0, 3.0]
VARIANTS = ["gpu_first", "cpu_first"]

def meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            m = re.match(r"([A-Za-z_()]+):\s+(\d+)", line)
            if m:
                d[m.group(1)] = int(m.group(2))
    return d

def avail_kb():
    return meminfo().get("MemAvailable", 0)

def loadavg():
    try:
        return float(open("/proc/loadavg").read().split()[0])
    except Exception:
        return -1.0

def run_probe(tag, nbytes, variant, reps, timeout_s):
    cmd = [BIN, "--bytes", str(nbytes), "--variant", variant, "--reps", str(reps), "--tag", tag]
    t0 = time.time()
    logpath = os.path.join(LOGS, tag + ".log")
    status = "ok"
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        rc = -9
        status = "timeout"
    wall = time.time() - t0
    with open(logpath, "w") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.write("STATUS: %s rc=%s wall=%.1fs\n" % (status, rc, wall))
        f.write("--- STDOUT ---\n" + out + "\n--- STDERR ---\n" + err + "\n")
    rec = None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                rec = json.loads(line)
            except Exception:
                pass
    if rec is None:
        rec = {"tag": tag, "variant": variant, "bytes": nbytes, "ok": False,
               "error": "no complete json (killed/timeout?)", "rc": rc,
               "raw_stdout": out[-2000:], "raw_stderr": err[-8000:]}
    rec["status"] = status if status != "ok" else ("ok" if rc in (0, 3) else "error")
    rec["rc"] = rc
    rec["wall_s"] = round(wall, 3)
    rec["log"] = os.path.relpath(logpath, HERE)
    rec["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
    return rec

PHASE_RE = re.compile(r"^\[(\S+) (\S+)\] (gpu_write|gpu_read_verify|cpu_touch)(?: rep=(\d+))? ms=([\d.]+) gbps=([\d.eE+-]+)(?: mismatches=(\d+))?(?: err=(.+))?$")

def parse_stderr_phases(err_text):
    phs = []
    for line in (err_text or "").splitlines():
        m = PHASE_RE.match(line.strip())
        if not m:
            continue
        name = m.group(3)
        rep = int(m.group(4)) if m.group(4) is not None else 0
        ph = {"name": name, "rep": rep, "ms": float(m.group(5)), "gbps": float(m.group(6)),
              "err": (m.group(8) or "no error")}
        if m.group(7) is not None:
            ph["mismatches"] = int(m.group(7))
            ph["first_bad"] = None
        phs.append(ph)
    return phs

def phase_map(rec):
    pm = {}
    phases = rec.get("phases") or []
    if not phases and rec.get("raw_stderr"):
        phases = parse_stderr_phases(rec.get("raw_stderr"))
        rec["partial_from_stderr"] = True
        rec["phases"] = phases
    for ph in phases:
        key = (ph.get("name"), ph.get("rep"))
        pm[key] = ph
    return pm

def summarize(rec, ratio, role):
    pm = phase_map(rec)
    def gbps(name, rep):
        p = pm.get((name, rep))
        return round(p["gbps"], 3) if p and "gbps" in p else None
    def ms(name, rep):
        p = pm.get((name, rep))
        return round(p["ms"], 3) if p and "ms" in p else None
    mism = 0
    first_bad = None
    for ph in rec.get("phases", []) or []:
        if "mismatches" in ph:
            mism += ph.get("mismatches", 0) or 0
            if ph.get("first_bad") is not None and first_bad is None:
                first_bad = ph["first_bad"]
    errs = []
    for ph in rec.get("phases", []) or []:
        if ph.get("err") and ph["err"] != "no error":
            errs.append(ph.get("name") + ":" + ph["err"])
    if rec.get("alloc_err") and rec["alloc_err"] != "no error":
        errs.append("alloc:" + rec["alloc_err"])
    m0 = rec.get("meminfo0", {})
    ma = rec.get("mem_after_alloc", {})
    mf = rec.get("mem_after_free", {})
    return {
        "role": role, "ratio": ratio,
        "variant": rec.get("variant"), "status": rec.get("status"),
        "bytes": rec.get("bytes"), "gib": round((rec.get("bytes") or 0) / 1024**3, 3),
        "load0": rec.get("load0"),
        "threads_rt": rec.get("threads_rt"),
        "cuda_free_before_kb": (rec.get("cuda_free_before") or 0) // 1024 if rec.get("cuda_free_before") else None,
        "cuda_total_kb": (rec.get("cuda_total") or 0) // 1024 if rec.get("cuda_total") else None,
        "partial": bool(rec.get("partial_from_stderr")),
        "avail_before_kb": m0.get("available_kb"),
        "swap_free_before_kb": m0.get("swap_free_kb"),
        "avail_after_alloc_kb": ma.get("available_kb"),
        "swap_free_after_alloc_kb": ma.get("swap_free_kb"),
        "avail_after_free_kb": mf.get("available_kb"),
        "swap_free_after_free_kb": mf.get("swap_free_kb"),
        "alloc_ms": round(rec.get("alloc_ms"), 3) if rec.get("alloc_ms") is not None else None,
        "cpu_touch_ms": ms("cpu_touch", 0),
        "cpu_touch_gbps": gbps("cpu_touch", 0),
        "write_first_ms": ms("gpu_write", 0),
        "write_first_gbps": gbps("gpu_write", 0),
        "write_steady_ms": ms("gpu_write", 1),
        "write_steady_gbps": gbps("gpu_write", 1),
        "read_first_ms": ms("gpu_read_verify", 0),
        "read_first_gbps": gbps("gpu_read_verify", 0),
        "read_steady_ms": ms("gpu_read_verify", 1),
        "read_steady_gbps": gbps("gpu_read_verify", 1),
        "mismatches": mism, "first_bad": first_bad,
        "ok": rec.get("ok"), "errs": ";".join(errs),
        "free_ms": round(rec.get("free_ms"), 2) if rec.get("free_ms") is not None else None,
        "wall_s": rec.get("wall_s"), "log": rec.get("log"),
    }

def wait_recover(base_kb, max_wait=45):
    """After a large allocation is freed, wait for MemAvailable to recover."""
    t0 = time.time()
    while time.time() - t0 < max_wait:
        a = avail_kb()
        if a >= max(int(0.75 * base_kb), 16 * 1024 * 1024):
            break
        time.sleep(2)
    return avail_kb()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", default=",".join(str(x) for x in RATIOS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=420, help="per-probe timeout seconds")
    ap.add_argument("--out", default="sweep")
    ap.add_argument("--base-kb", type=int, default=0, help="override free-at-start baseline (kB)")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True); os.makedirs(LOGS, exist_ok=True)

    ratios = [float(x) for x in args.ratios.split(",")]
    variants = args.variants.split(",")

    mi = meminfo()
    base_kb = args.base_kb or mi["MemAvailable"]
    records = []
    meta = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "base_free_kb": base_kb, "base_free_gib": round(base_kb / 1024**2, 3),
        "cap_gib": 60, "min_avail_gib": 8,
        "meminfo_start": {k: mi.get(k) for k in ["MemTotal","MemAvailable","MemFree","SwapTotal","SwapFree"]},
        "sizes_gib": {str(r): round(min(r * base_kb / 1024**2, 60.0), 3) for r in ratios},
        "load_start": loadavg(),
        "host": open("/proc/sys/kernel/hostname").read().strip() if os.path.exists("/proc/sys/kernel/hostname") else "",
    }

    # baseline in-pool small buffer (512 MiB) for hysteresis reference
    baseline = None

    def do_small(tag, role):
        nonlocal baseline
        if avail_kb() < MIN_AVAIL_KB:
            print("ABORT small probe %s: MemAvailable < 8 GiB" % tag, flush=True)
            return None
        rec = run_probe(tag, 512 * 1024**2, "gpu_first", args.reps, 120)
        s = summarize(rec, None, role)
        records.append((rec, s))
        return s

    base_rec = do_small("baseline_512MiB", "baseline")
    if base_rec:
        baseline = base_rec
    print("baseline: write_steady=%s GB/s read_steady=%s GB/s ok=%s" % (
        base_rec and base_rec["write_steady_gbps"], base_rec and base_rec["read_steady_gbps"],
        base_rec and base_rec["ok"]), flush=True)

    for r in ratios:
        nbytes = int(min(r * base_kb * 1024, CAP_BYTES))
        nbytes = (nbytes // 1024) * 1024
        print("\n=== ratio %.3f -> %.3f GiB (%d bytes) ===" % (r, nbytes / 1024**3, nbytes), flush=True)
        for v in variants:
            a = avail_kb()
            if a < MIN_AVAIL_KB:
                print("ABORT step r=%s v=%s: MemAvailable %.2f GiB < 8 GiB" % (r, v, a / 1024**2), flush=True)
                rec = {"tag": "r%s_%s" % (r, v), "variant": v, "bytes": nbytes, "ok": False,
                       "status": "aborted_low_mem", "phases": [], "error": "MemAvailable %.2f GiB < 8 GiB" % (a / 1024**2)}
                records.append((rec, summarize(rec, r, "sweep")))
                continue
            tag = "r%s_%s" % (str(r).replace(".", "p"), v)
            print("run %s  avail_before=%.2f GiB load=%.2f" % (tag, a / 1024**2, loadavg()), flush=True)
            rec = run_probe(tag, nbytes, v, args.reps, args.timeout)
            s = summarize(rec, r, "sweep")
            records.append((rec, s))
            print("  -> status=%s ok=%s write_first=%s write_steady=%s read_steady=%s mism=%s wall=%.1fs" % (
                s["status"], s["ok"], s["write_first_gbps"], s["write_steady_gbps"],
                s["read_steady_gbps"], s["mismatches"], rec.get("wall_s", -1)), flush=True)
            wait_recover(base_kb)
            time.sleep(1)
        # hysteresis after this ratio's two variants
        s = do_small("hyst_r%s_512MiB" % str(r).replace(".", "p"), "hysteresis")
        if s:
            print("  hysteresis(r=%.2f): write_steady=%s read_steady=%s ok=%s" % (
                r, s["write_steady_gbps"], s["read_steady_gbps"], s["ok"]), flush=True)

    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["meminfo_end"] = {k: meminfo().get(k) for k in ["MemTotal","MemAvailable","MemFree","SwapTotal","SwapFree"]}

    jsonl_path = os.path.join(RES, args.out + ".jsonl")
    with open(jsonl_path, "w") as f:
        for rec, s in records:
            f.write(json.dumps({"summary": s, "raw": rec}) + "\n")

    cols = ["role","ratio","variant","status","bytes","gib","load0","threads_rt",
            "cuda_free_before_kb","cuda_total_kb","partial",
            "avail_before_kb","avail_after_alloc_kb","swap_free_before_kb","swap_free_after_alloc_kb",
            "avail_after_free_kb","swap_free_after_free_kb","alloc_ms","cpu_touch_ms","cpu_touch_gbps",
            "write_first_ms","write_first_gbps","write_steady_ms","write_steady_gbps",
            "read_first_ms","read_first_gbps","read_steady_ms","read_steady_gbps",
            "mismatches","first_bad","ok","errs","free_ms","wall_s","log"]
    csv_path = os.path.join(RES, args.out + ".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for rec, s in records:
            w.writerow(s)
    meta_path = os.path.join(RES, args.out + "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print("\nwrote", jsonl_path, csv_path, meta_path, flush=True)

if __name__ == "__main__":
    main()
