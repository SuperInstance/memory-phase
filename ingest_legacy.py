#!/usr/bin/env python3
"""Ingest legacy log files (logs/<tag>.log from run_sweep, and gauge .out/.err) into results/raw/<tag>.json."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "raw"); os.makedirs(RAW, exist_ok=True)
LOGS = os.path.join(HERE, "logs")

def parse_ps_log(path):
    txt = open(path).read()
    out = ""
    m = re.search(r"--- STDOUT ---\n(.*?)\n--- STDERR ---", txt, re.S)
    if m: out = m.group(1)
    st = re.search(r"STATUS:\s+(\S+)\s+rc=(\S+)\s+wall=([\d.]+)s", txt)
    status = st.group(1) if st else "unknown"; rc = st.group(2) if st else None
    wall = float(st.group(3)) if st else None
    rec = None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try: rec = json.loads(line)
            except Exception: pass
    if rec is None: return None
    rec["_status"] = status if status != "ok" else ("ok" if str(rc) in ("0", "3") else "error")
    rec["_rc"] = rc; rec["_wall_s"] = wall; rec["_log"] = os.path.relpath(path, HERE)
    return rec

def parse_gauge(out_path, err_path, tag, variant, bytes_, role, ratio):
    txt = open(out_path).read()
    rec = None
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try: rec = json.loads(line)
            except Exception: pass
    if rec is None:
        return None
    err = open(err_path).read()
    m = re.search(r"EXIT=(\S+)", err)
    rec["_status"] = "ok" if rec.get("ok") else "gpu_fault"
    rec["_rc"] = m.group(1) if m else None
    rec["_role"] = role; rec["_ratio"] = ratio; rec["_log"] = os.path.relpath(out_path, HERE)
    return rec

jobs = [
    ("r0p5_gpu_first.log", {"_role": "sweep", "_ratio": "0.5", "_tag_fix": None}),
    ("r0p5_cpu_first.log", {"_role": "sweep", "_ratio": "0.5"}),
    ("baseline_512MiB.log", {"_role": "baseline", "_ratio": ""}),
    ("hyst_r0p5_512MiB.log", {"_role": "hysteresis", "_ratio": "0.5"}),
]
for fn, meta in jobs:
    p = os.path.join(LOGS, fn); rec = parse_ps_log(p)
    if rec:
        rec.update(meta); rec["_tag_fix"] = None
        tag = fn.replace(".log", "")
        with open(os.path.join(RAW, tag + ".json"), "w") as f: json.dump(rec, f, indent=2)
        print("ingested", fn, "->", tag, rec.get("_status"))
gauge_jobs = [
    ("gauge48.out", "gauge48.err", "gauge48", "gpu_first", 51539607552, "fine", "0.905"),
    ("gauge60.out", "gauge60.err", "gauge60", "gpu_first", 64424509440, "sweep", "1.13"),
]
for o, e, tag, v, b, role, ratio in gauge_jobs:
    rec = parse_gauge(os.path.join(LOGS, o), os.path.join(LOGS, e), tag, v, b, role, ratio)
    if rec:
        with open(os.path.join(RAW, tag + ".json"), "w") as f: json.dump(rec, f, indent=2)
        print("ingested", o, "->", tag, rec.get("_status"), "ok=", rec.get("ok"))
