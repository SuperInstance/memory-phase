# memory-phase — unified-memory paging cliff on Jetson Thor

Experiment #5 from `fleet-handoff/reports/groundbreaking-experiments.md`: oversubscribe CUDA
managed memory past the free pool on a 122.7 GiB coherent Blackwell Thor (sm_110a, CUDA 13.5) and
map where streaming bandwidth collapses and whether correctness survives.

**Full report:** [memory-phase.md](memory-phase.md) · **Data:** [results/results.csv](results/results.csv),
[results/results.json](results/results.json), [results/table.md](results/table.md),
[results/raw/](results/raw/) · **Raw logs:** [logs/](logs/)

## Headline (contended box; base free-at-start 53.00 GiB) [MEASURED]

- **Write-throughput cliff:** steady GPU streaming write collapses between **40 GiB (0.755×,
  67.2 GB/s)** and **48 GiB (0.906×, 8.8 GB/s)** — a >7× drop. At 53 GiB (1.00×) it is 3.3 GB/s.
  Read bandwidth only degrades 75.7 → 44–46 GB/s.
- **Hard oversubscription cliff:** **53 GiB (1.000×) completes all phases with 0 mismatches;
  56 GiB (1.057×) and 60 GiB (1.132×) die with `illegal memory access` + kernel Xid 109/31
  (MMU fault on a PTE write).** Required ratios r=1.25–3.0 are capped at 60 GiB by the safety cap
  and all hard-fail.
- **Correctness verdict:** no silent corruption. 203.21 billion 32-bit elements (812.8 GB read
  back) verified bitwise across 14 completed verifying runs → **0 mismatches**. Failure at the
  boundary is loud (GPU MMU fault) or a timeout, never a wrong checksum. Swap here is 16 GiB zram +
  unused 32 GiB swapfile, so there is no large slow-but-correct disk-paging tier.
- **Hysteresis:** none. A 512 MiB in-pool buffer regains 74–80 GB/s write / 82–106 GB/s read after
  every oversubscription attempt, including after the 56 GiB fault.

## Table (required ratios)

| r | alloc | variant | GPU write steady | GPU read verify | mismatches | outcome |
|---:|---:|---|---:|---:|---:|---|
| 0.5 | 26.50 GiB | gpu_first | 83.3 GB/s | 75.7 → 73.8 GB/s | 0 | OK |
| 0.5 | 26.50 GiB | cpu_first | 79.5 GB/s (after CPU touch 12.8 GB/s) | 71.1 → 72.2 GB/s | 0 | OK |
| 1.0 | 53.00 GiB | gpu_first | 3.3 GB/s (first write 0.40 GB/s) | 44.9 → 45.9 GB/s | 0 | phases OK; killed in cudaFree |
| 1.0 | 53.00 GiB | cpu_first | 6.4 GB/s (CPU touch 6.79 GB/s) | 45.3 → 47.3 GB/s | 0 | OK |
| 1.25–3.0 | 60.00 GiB (cap) | gpu_first | — | — | not reached | GPU MMU fault (Xid 109/31) |
| 1.25–3.0 | 60.00 GiB (cap) | cpu_first | — | — | not reached | CPU touch did not finish in 280 s; killed |

Fine sweep (gpu_first): 40 GiB 67.2 GB/s → 48 GiB 8.8 → 50 GiB 7.5 → 52 GiB 6.4 → 53 GiB 3.3 →
56 GiB fault → 60 GiB fault. See the report for full tables, unedited excerpts, contention notes
and claim tags.

## Files

| file | purpose |
|---|---|
| `paging_cliff.cu` | CUDA harness: deterministic pattern fill + exact bitwise verify; `gpu_first` / `cpu_first`; events+sync timing |
| `probes.py` | single-probe wrapper: safety gate (MemAvailable ≥ 8 GiB), timeout, raw JSON persisted to `results/raw/` |
| `run_sweep.py` | ratio sweep orchestrator (used for the 0.5/1.0 in-pool stage) |
| `run_boundary.sh` | boundary + oversubscription probe sequence actually run |
| `ingest_legacy.py` | ingest early logs into `results/raw/` |
| `make_results.py` | aggregate raw JSON → `results/results.csv`, `results.json`, `table.md` |
| `logs/` | full stdout/stderr per probe |
| `results/` | raw JSON, CSV/JSON tables, Xid kernel-log excerpt |

## Reproduce

```bash
export PATH=/usr/local/cuda/bin:$PATH
nvcc -O3 -arch=sm_110a -o paging_cliff paging_cliff.cu   # SASS only; never PTX/JIT on CUDA 13.5

# single probe (bytes cap: 60 GiB = 64424509440; check free -g first)
./paging_cliff --bytes 28454617088 --variant gpu_first --reps 2 --tag demo

# safe wrapper + fine sweep of the boundary
python3 probes.py --tag probe_40g --bytes 42949672960 --variant gpu_first --reps 2 --timeout 140 --role fine
python3 make_results.py
```

Notes: sizes are `min(r × MemAvailable_at_start, 60 GiB)`; the cap binds for r ≥ 1.25 at a 53 GiB
free-at-start. `cudaDeviceProp::unifiedMemory` is gone in CUDA 13.5 — attributes via
`cudaDeviceGetAttribute`. Tested on a contended box (other llama-server/GEMM lanes); absolute
bandwidth is contended, the size-dependent cliffs are ~7× and a hard fault.

## License / provenance

Generated 2026-12-29 on Casey's Jetson Thor by the fleet experiment lane (experiment #5).
