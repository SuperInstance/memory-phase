#!/usr/bin/env python3
"""Aggregate results/raw/*.json into results/results.csv, results/results.json, results/table.md."""
import csv, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "raw")
RES = os.path.join(HERE, "results")
BASE_KB = 55575424  # free-at-start (MemAvailable) at official sweep start: 53.0 GiB
BASE_BYTES = BASE_KB * 1024

def phase_sets(rec):
    pms = rec.get("phases") or []
    by = {}
    for p in pms:
        by.setdefault(p.get("name"), []).append(p)
    return by

def summarize(rec):
    by = phase_sets(rec)
    ws = by.get("gpu_write", [])
    rs = by.get("gpu_read_verify", [])
    ct = by.get("cpu_touch", [])
    def ph(arr, idx):
        if not arr: return None
        return arr[idx] if -len(arr) <= idx < len(arr) else None
    w_first = ph(ws, 0)
    w_last = ph(ws, -1) if len(ws) > 1 else None
    r_first = ph(rs, 0)
    r_last = ph(rs, -1) if len(rs) > 1 else None
    mism = 0; first_bad = None; errs = []
    for p in rec.get("phases") or []:
        if "mismatches" in p:
            mism += p.get("mismatches", 0) or 0
            if p.get("first_bad") is not None and first_bad is None:
                first_bad = p["first_bad"]
        if p.get("err") and p["err"] != "no error":
            errs.append("%s:%s" % (p.get("name"), p["err"]))
    if rec.get("alloc_err") and rec["alloc_err"] != "no error":
        errs.append("alloc:" + rec["alloc_err"])
    mi = rec.get("meminfo_before") or {}
    m0 = rec.get("meminfo0") or {}
    ma = rec.get("mem_after_alloc") or {}
    mf = rec.get("mem_after_free") or {}
    after = rec.get("meminfo_after") or {}
    avail_before = mi.get("MemAvailable", m0.get("available_kb"))
    swap_before = mi.get("SwapFree", m0.get("swap_free_kb"))
    bytes_ = rec.get("bytes") or 0
    def rnd(x, n=3):
        return round(x, n) if isinstance(x, (int, float)) else None
    return {
        "tag": rec.get("tag"),
        "role": rec.get("_role", ""),
        "ratio_declared": rec.get("_ratio", ""),
        "ratio_bytes_over_base": rnd(bytes_ / BASE_BYTES, 4) if BASE_BYTES else None,
        "variant": rec.get("variant"),
        "status": rec.get("_status", ""),
        "ok": rec.get("ok"),
        "bytes": bytes_,
        "gib": rnd(bytes_ / 1024**3, 3),
        "base_free_gib": rnd(BASE_KB / 1024**2, 3),
        "avail_before_gib": rnd(avail_before / 1024**2, 2) if avail_before else None,
        "swap_free_before_gib": rnd(swap_before / 1024**2, 2) if swap_before else None,
        "cuda_free_before_gib": rnd((rec.get("cuda_free_before") or 0) / 1024**3, 2) if rec.get("cuda_free_before") else None,
        "alloc_ms": rnd(rec.get("alloc_ms")),
        "cpu_touch_ms": rnd(ct[0]["ms"]) if ct else None,
        "cpu_touch_gbps": rnd(ct[0]["gbps"]) if ct else None,
        "avail_after_alloc_gib": rnd(ma.get("available_kb", 0) / 1024**2, 2) if ma else None,
        "swap_free_after_alloc_gib": rnd(ma.get("swap_free_kb", 0) / 1024**2, 2) if ma else None,
        "write_first_ms": rnd(w_first["ms"]) if w_first else None,
        "write_first_gbps": rnd(w_first["gbps"]) if w_first else None,
        "write_steady_ms": rnd(w_last["ms"]) if w_last else None,
        "write_steady_gbps": rnd(w_last["gbps"]) if w_last else None,
        "read_first_ms": rnd(r_first["ms"]) if r_first else None,
        "read_first_gbps": rnd(r_first["gbps"]) if r_first else None,
        "read_steady_ms": rnd(r_last["ms"]) if r_last else None,
        "read_steady_gbps": rnd(r_last["gbps"]) if r_last else None,
        "mismatches": mism,
        "first_bad": first_bad,
        "errs": ";".join(errs),
        "free_ms": rnd(rec.get("free_ms")),
        "avail_after_free_gib": rnd(mf.get("available_kb", 0) / 1024**2, 2) if mf else rnd(after.get("MemAvailable", 0) / 1024**2, 2),
        "wall_s": rec.get("_wall_s"),
        "load0": rec.get("load0"),
        "log": rec.get("_log"),
    }

def main():
    recs = []
    for p in sorted(glob.glob(os.path.join(RAW, "*.json"))):
        try:
            recs.append(json.load(open(p)))
        except Exception as e:
            print("skip", p, e, file=sys.stderr)
    rows = [summarize(r) for r in recs]
    order = {"baseline": 0, "sweep": 1, "fine": 2, "hysteresis": 3}
    rows.sort(key=lambda x: (order.get(x["role"], 9), float(x["ratio_declared"]) if x["ratio_declared"] not in ("", None) else 0.0, str(x["variant"]), str(x["tag"])))
    cols = list(rows[0].keys()) if rows else []
    csv_path = os.path.join(RES, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for row in rows: w.writerow(row)
    json_path = os.path.join(RES, "results.json")
    with open(json_path, "w") as f:
        json.dump({"base_free_kb": BASE_KB, "base_free_gib": round(BASE_KB / 1024**2, 3),
                   "generated": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
                   "points": rows}, f, indent=2)
    # markdown table
    with open(os.path.join(RES, "table.md"), "w") as f:
        f.write("| tag | role | ratio | variant | GiB | status | ok | swap_free_before GiB | alloc ms | CPU touch GB/s | write first GB/s | write steady GB/s | read first GB/s | read steady GB/s | mismatches | wall s |\n")
        f.write("|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for x in rows:
            def fmt(v, p=2):
                return "" if v is None else (("%%.%df" % p) % v if isinstance(v, (int, float)) else str(v))
            f.write("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n" % (
                x["tag"], x["role"], x["ratio_declared"], x["variant"], fmt(x["gib"], 2) if x["gib"] else "",
                x["status"], x["ok"], fmt(x["swap_free_before_gib"], 1), fmt(x["alloc_ms"], 2),
                fmt(x["cpu_touch_gbps"], 1), fmt(x["write_first_gbps"], 1), fmt(x["write_steady_gbps"], 1),
                fmt(x["read_first_gbps"], 1), fmt(x["read_steady_gbps"], 1), x["mismatches"], fmt(x["wall_s"], 1)))
    print("wrote", csv_path, json_path, "rows:", len(rows))
    for x in rows:
        print("%-28s %-10s r=%-5s %-10s %7s GiB %-9s ok=%-5s w_first=%-7s w_steady=%-7s r_first=%-7s r_steady=%-7s mism=%s" % (
            x["tag"], x["role"], x["ratio_declared"], x["variant"], x["gib"], x["status"], x["ok"],
            x["write_first_gbps"], x["write_steady_gbps"], x["read_first_gbps"], x["read_steady_gbps"], x["mismatches"]))

if __name__ == "__main__":
    main()
