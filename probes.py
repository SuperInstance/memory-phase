#!/usr/bin/env python3
"""Run one paging_cliff probe, persist raw JSON + summary immediately to results/raw/."""
import argparse, json, os, re, subprocess, sys, time, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "paging_cliff")
RAW = os.path.join(HERE, "results", "raw")
LOGS = os.path.join(HERE, "logs")
MIN_AVAIL_KB = 8 * 1024 * 1024

def meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            m = re.match(r"([A-Za-z_()]+):\s+(\d+)", line)
            if m:
                d[m.group(1)] = int(m.group(2))
    return d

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
            ph["mismatches"] = int(m.group(7)); ph["first_bad"] = None
        phs.append(ph)
    return phs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bytes", type=int, required=True)
    ap.add_argument("--variant", default="gpu_first")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--ratio", default="")
    ap.add_argument("--role", default="sweep")
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True); os.makedirs(LOGS, exist_ok=True)

    mi = meminfo()
    rec = {"tag": args.tag, "variant": args.variant, "bytes": args.bytes, "role": args.role,
           "ratio": args.ratio, "meminfo_before": mi, "ts": datetime.datetime.now().isoformat(timespec="seconds")}
    if mi.get("MemAvailable", 0) < MIN_AVAIL_KB:
        rec.update({"status": "aborted_low_mem", "ok": False, "phases": [],
                    "error": "MemAvailable %.2f GiB < 8 GiB before start" % (mi["MemAvailable"] / 1024**2)})
        with open(os.path.join(RAW, args.tag + ".json"), "w") as f:
            json.dump(rec, f, indent=2)
        print("ABORT", args.tag, rec["error"], flush=True)
        return 0

    cmd = [BIN, "--bytes", str(args.bytes), "--variant", args.variant, "--reps", str(args.reps), "--tag", args.tag]
    t0 = time.time()
    status = "ok"; rc = None; out = ""; err = ""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        rc = -9; status = "timeout"
    wall = time.time() - t0
    logpath = os.path.join(LOGS, args.tag + ".log")
    with open(logpath, "w") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.write("STATUS: %s rc=%s wall=%.1fs\n" % (status, rc, wall))
        f.write("--- STDOUT ---\n" + out + "\n--- STDERR ---\n" + err + "\n")

    parsed = None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try: parsed = json.loads(line)
            except Exception: pass
    if parsed is None:
        parsed = {"tag": args.tag, "variant": args.variant, "bytes": args.bytes, "ok": False,
                  "phases": parse_stderr_phases(err), "_partial_from_stderr": True,
                  "error": "no complete json (timeout or kill)", "raw_stderr_tail": err[-4000:]}
    parsed["_status"] = status if status != "ok" else ("ok" if rc in (0, 3) else "error")
    parsed["_rc"] = rc; parsed["_wall_s"] = round(wall, 3)
    parsed["_role"] = args.role; parsed["_ratio"] = args.ratio
    parsed["_log"] = os.path.relpath(logpath, HERE)
    rec.update(parsed)
    rec["meminfo_after"] = meminfo()
    with open(os.path.join(RAW, args.tag + ".json"), "w") as f:
        json.dump(rec, f, indent=2)
    pms = rec.get("phases") or []
    def last(nm):
        xs = [p for p in pms if p.get("name") == nm]
        return xs[-1] if xs else None
    w = last("gpu_write"); r = last("gpu_read_verify")
    print("%s status=%s ok=%s wall=%.1fs write=%s read=%s mism=%s" % (
        args.tag, rec["_status"], rec.get("ok"), wall,
        ("%.1f GB/s" % w["gbps"]) if w else "-",
        ("%.1f GB/s" % r["gbps"]) if r else "-",
        sum(p.get("mismatches", 0) or 0 for p in pms if "mismatches" in p)), flush=True)

if __name__ == "__main__":
    main()
