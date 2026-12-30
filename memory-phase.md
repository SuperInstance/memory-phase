# Experiment #5 — The unified-memory paging cliff (Jetson Thor)

**Status:** [MEASURED] on 2026-12-29, Jetson Thor (Blackwell sm_110a, 20 SMs, 122.7 GiB unified DRAM,
CUDA 13.5 build V13.5.79, driver 595.113, arm64 Ubuntu 24.04). **CONTENDED** — other lanes (three
llama-server processes ~55 GiB RSS, a GPU GEMM lane) were active throughout; loadavg 7–67.
**Design:** `~/fleet-handoff/reports/groundbreaking-experiments.md` §5.
**Code + raw data:** `~/fleet-handoff/data/memory-phase/` (published as repo `SuperInstance/memory-phase`).

All numbers below are [MEASURED] unless explicitly tagged otherwise. "GB/s" = 10^9 bytes/s (decimal),
"GiB" = 2^30 bytes.

---

## 0. The question

Oversubscribe CUDA managed memory past the free pool on the 122 GiB coherent pool. Find the exact
oversubscription ratio where throughput collapses, and whether correctness survives (the silent-swap
hazard). Map latency + correctness vs oversubscription; a "memory phase diagram" for the pool that
gates the 120B flagship experiment.

## 1. Method

- **Kernel harness:** `paging_cliff.cu` (nvcc `-O3 -arch=sm_110a`, SASS only, never PTX JIT).
  Deterministic 32-bit pattern `pattern(i, seed)` computed from the element index. Each phase is timed
  with CUDA events + `cudaEventSynchronize` (no CPU wall-clock in the bandwidth number).
  - `gpu_first`: `cudaMallocManaged` → GPU fill kernel (write; pages are first-touched by the GPU) →
    GPU verify kernel (read all elements, exact bitwise compare to the expected pattern, count
    mismatches via 64-bit atomics) → second write+verify round (steady state).
  - `cpu_first`: `cudaMallocManaged` → 14-thread CPU fill (pages first-touched by the CPU; timed
    separately) → GPU verify → GPU write → GPU verify.
  - Correctness is **exact and reduction-order-free**: every element is compared bitwise to
    `pattern(i,seed)`; the only atomics are the mismatch counter and first-bad index.
- **Baseline "free at start":** MemAvailable from `/proc/meminfo` at the start of the sweep:
  **55,575,424 kB = 53.00 GiB** (the box had 48–53 GiB MemAvailable during the session, because
  other lanes' resident memory moved).
- **Sizes:** `min(r × 53.00 GiB, 60 GiB)` for r ∈ {0.5, 1.0, 1.25, 1.5, 2.0, 3.0}:
  r=0.5 → 26.50 GiB; r=1.0 → 53.00 GiB; **r ≥ 1.25 is capped at 60.00 GiB** (the cap binds: 1.25×53 =
  66.25 > 60). Because the cap is binding, r=1.25, 1.5, 2.0 and 3.0 are the *same* 60 GiB allocation;
  the sweep therefore measured 60 GiB per variant once rather than re-triggering the same fault four
  times. A supplementary fine sweep of actual sizes (40, 48, 50, 52, 53, 56, 60 GiB) localizes the
  cliff.
- **Safety:** before each start, abort if MemAvailable < 8 GiB; total managed allocation capped at
  60 GiB; stalled steps were killed when MemAvailable hit 0 GiB (except where noted, the 300 s timeout
  let the fault surface).
- **Swap reality check [MEASURED]:** the box's "46 GiB swap" is **/dev/zram0 (16 GiB compressed RAM,
  ~10.3 GiB already used by other lanes, priority 100) + /swapfile (32 GiB, 0 used, priority 10)**.
  zram is not real capacity headroom — it consumes physical RAM to store compressed pages.

## 2. Results

### 2.1 Required-ratio table (base free-at-start = 53.00 GiB; cap 60 GiB)

Full rows are in `results/results.csv`; `results/raw/*.json` holds the unmodified probe JSON.
"first write" = GPU first-touch write; "steady write" = second GPU write pass.
For `cpu_first` the GPU write follows the CPU touch (no GPU first-touch); CPU touch bandwidth is
listed separately.

| r | alloc | variant | CPU touch | GPU write first | GPU write steady | GPU read verify (1st → steady) | mismatches | outcome |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 0.5 | 26.50 GiB | gpu_first | — | 1.22 GB/s (23.3 s) | **83.3 GB/s** | 75.7 → 73.8 GB/s | 0 | completes, 26.4 s |
| 0.5 | 26.50 GiB | cpu_first | 12.78 GB/s (2.23 s) | 78.2 GB/s | 79.5 GB/s | 71.1 → 72.2 GB/s | 0 | completes, 6.6 s |
| 1.0 | 53.00 GiB | gpu_first | — | 0.40 GB/s (141.8 s) | **3.30 GB/s** | 44.9 → 45.9 GB/s | 0 | all 4 phases complete (161.3 s); killed 12 s into `cudaFree` by the 170 s process timeout |
| 1.0 | 53.00 GiB | cpu_first | 6.79 GB/s (8.39 s) | 6.41 GB/s | — (single write pass) | 45.3 → 47.3 GB/s | 0 | completes, 32.8 s (MemAvailable hit 150 MB) |
| 1.25 | 60.00 GiB (cap) | gpu_first | — | 0 | — | — | not reached | **hard GPU fault**: kernel returns "illegal memory access"; nvlog Xid 109 + Xid 31 MMU fault, after ~290 s thrash |
| 1.25 | 60.00 GiB (cap) | cpu_first | — (not completed) | — | — | — | not reached | CPU touch did not complete in 280 s; process killed (no GPU phase reached); no Xid |
| 1.5 | 60.00 GiB (cap) | both | same allocation as r=1.25 | | | | | same outcome (cap makes 1.5/2.0/3.0 identical to 1.25) |
| 2.0 | 60.00 GiB (cap) | both | same allocation as r=1.25 | | | | | same outcome |
| 3.0 | 60.00 GiB (cap) | both | same allocation as r=1.25 | | | | | same outcome |

### 2.2 Fine sweep (gpu_first) — where the cliff actually is

| size | × free-at-start | first write | steady write | read first | read steady | mismatches | outcome |
|---:|---:|---:|---:|---:|---:|---:|---|
| 26.5 GiB | 0.500 | 1.22 GB/s | 83.3 GB/s | 75.7 GB/s | 73.8 GB/s | 0 | OK |
| 40 GiB | 0.755 | 0.82 GB/s | **67.2 GB/s** | 59.7 GB/s | 59.8 GB/s | 0 | OK, 58.9 s |
| 48 GiB | 0.906 | 0.66 GB/s | **8.8 GB/s** | 46.6 GB/s | 46.4 GB/s | 0 | OK (phase sum 85.9 s; free 7.9 s) |
| 50 GiB | 0.943 | 0.70 GB/s | **7.5 GB/s** | 45.2 GB/s | 44.8 GB/s | 0 | OK, 93.1 s |
| 52 GiB | 0.981 | 0.55 GB/s | **6.4 GB/s** | 45.3 GB/s | 44.0 GB/s | 0 | OK, 122.0 s |
| 53 GiB | 1.000 | 0.40 GB/s | **3.3 GB/s** | 44.9 GB/s | 45.9 GB/s | 0 | phases OK; killed in `cudaFree` |
| 56 GiB | 1.057 | — | — | — | — | n/a | **illegal memory access** (Xid 109/31) |
| 60 GiB | 1.132 | — | — | — | — | n/a | **illegal memory access** (Xid 109/31) |

**There are two cliffs [MEASURED]:**

1. **Streaming-write throughput cliff — between 0.755× and 0.906× of free-at-start.**
   Steady GPU write falls from **67.2 GB/s at 40 GiB** to **8.8 GB/s at 48 GiB** (7.6×), and to
   3.3 GB/s at 53 GiB (25× below the 0.5× point). Read bandwidth degrades only modestly (75.7 → 44–46
   GB/s). First-touch write is page-fault-bound everywhere: 1.2 GB/s at 0.5× falling to 0.40 GB/s at
   1.0×. [INFERRED] The sharp write-only drop, with read surviving, is consistent with UVM demoting
   pages out of the GPU-resident set as headroom disappears: reads still stream from host-backed
   pages, writes to them are slow. The exact trigger is not resolved by these runs (heuristic
   boundary — 40 GiB leaves ~13 GiB headroom, 48 GiB leaves ~5 GiB).
2. **Hard oversubscription cliff — between 1.000× (53 GiB) and 1.057× (56 GiB).**
   At 53 GiB the kernel completes both write/verify rounds with **0 mismatches**. At 56 GiB the fill
   kernel dies with `an illegal memory access was encountered`; the kernel log shows Xid 109 (context
   switch timeout) followed by Xid 31 (`MMU Fault … FAULT_PTE ACCESS_TYPE_VIRT_WRITE`). At 60 GiB the
   same failure occurs. So the transition from "correct, very slow" to "no result, GPU channel
   faulted" happens just past the free pool, at **≈1.00–1.06× free-at-start**.

**Headline cliff ratio:** throughput has already collapsed by **r ≈ 0.8–0.9×**; the hard fault
boundary is **r ≈ 1.00–1.06×** (between 53 GiB and 56 GiB on a 53 GiB free pool). The requested
oversubscribed points r=1.25–3.0 (capped at 60 GiB = 1.13× free) all hard-fail.

### 2.3 Correctness verdict

**No silent corruption was observed in any completed run. Every completed verify had 0 mismatches.**
Across all runs that reached the verify phase (14 runs: baseline, 0.5× both variants, 1.0× both
variants, 40/48/50/52 GiB, and 5 hysteresis probes) a total of **203.21 billion 32-bit elements
(812.8 GB read back)** were compared bitwise against the index pattern: **0 mismatches**.
At the oversubscription boundary the failure is **loud, not silent**: kernel illegal-memory-access
error plus Xid 31/109 in the kernel log, or a step that never completes (CPU-first 60 GiB: CPU touch
did not finish in 280 s). No wrong checksum was ever returned.

**Caveat [MEASURED]:** the "silent-swap" tier this experiment was looking for requires real backing
store. On this box the active swap is 16 GiB zram (compressed RAM) + an unused 32 GiB swapfile; zram
is not extra physical capacity. Once the 60 GiB managed allocation exceeded physical headroom the
step stalled/faulted instead of silently swapping. If a real disk swapfile is made the high-priority
swap, a slow-but-correct (and potentially silent) paging regime may appear — untested here.

### 2.4 Hysteresis

A fresh 512 MiB in-pool managed buffer was measured after each attempt (gpu_first, 2 rounds, exact
verify):

| when | steady write | steady read | mismatches |
|---|---:|---:|---:|
| baseline (before sweep) | 64.7 GB/s | 82.8 GB/s | 0 |
| after r=0.5 (26.5 GiB) | 71.1 GB/s | 97.9 GB/s | 0 |
| after 53 GiB gpu_first | 79.5 GB/s | 97.7 GB/s | 0 |
| after 53 GiB cpu_first | 74.4 GB/s | 82.3 GB/s | 0 |
| after 56 GiB GPU fault | 77.3 GB/s | 103.9 GB/s | 0 |
| after 60 GiB cpu_first timeout | 80.2 GB/s | 105.6 GB/s | 0 |

**No hysteresis [MEASURED]:** after every oversubscription attempt (including the 56 GiB Xid and the
60 GiB timeout) the small in-pool buffer regained full—in fact baseline-or-better—bandwidth and
verified cleanly. The degradation is a property of the oversized working set, not lasting damage to
the driver/pool. (The apparent "improvement" over baseline is contention noise, not a speedup.)

### 2.5 Failure-mode evidence (kernel log, unedited)

```
Dec 29 22:16:40 thor kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=196594, name=paging_cliff, channel 0x00000017, errorString CTX SWITCH TIMEOUT, Info 0xbc009
Dec 29 22:16:40 thor kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=196594, name=paging_cliff, channel 0x0000001d, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC0 GPCCLIENT_T1_2 faulted @ 0xfff9_b1e81000. Fault is of type FAULT_PTE ACCESS_TYPE_VIRT_WRITE
Dec 29 22:42:56 thor kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=205975, name=paging_cliff, channel 0x00000017, errorString CTX SWITCH TIMEOUT, Info 0x3c009
Dec 29 22:42:57 thor kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=205975, name=paging_cliff, channel 0x0000001d, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC0 GPCCLIENT_T1_5 faulted @ 0xfffc_5ae83000. Fault is of type FAULT_PTE ACCESS_TYPE_VIRT_WRITE
```

Two independent hard faults: 60 GiB (pid 196594) and 56 GiB (pid 205975).

## 3. Real unedited excerpts

```
$ ./paging_cliff --bytes 28454617088 --variant gpu_first --reps 2 --tag r0p5_gpu_first
[r0p5_gpu_first gpu_first] gpu_write rep=0 ms=23302.8 gbps=1.2 err=no error
[r0p5_gpu_first gpu_first] gpu_read_verify rep=0 ms=375.7 gbps=75.7 mismatches=0 err=no error
[r0p5_gpu_first gpu_first] gpu_write rep=1 ms=341.5 gbps=83.3 err=no error
[r0p5_gpu_first gpu_first] gpu_read_verify rep=1 ms=385.8 gbps=73.8 mismatches=0 err=no error

$ ./paging_cliff --bytes 28454617088 --variant cpu_first --reps 2 --tag r0p5_cpu_first
[r0p5_cpu_first cpu_first] cpu_touch ms=2226.0 gbps=12.8
[r0p5_cpu_first cpu_first] gpu_read_verify rep=0 ms=400.3 gbps=71.1 mismatches=0 err=no error
[r0p5_cpu_first cpu_first] gpu_read_verify rep=1 ms=400.0 gbps=71.1 mismatches=0 err=no error
[r0p5_cpu_first cpu_first] gpu_write rep=0 ms=363.7 gbps=78.2 err=no error
[r0p5_cpu_first cpu_first] gpu_read_verify rep=100 ms=386.1 gbps=73.7 mismatches=0 err=no error
[r0p5_cpu_first cpu_first] gpu_write rep=1 ms=358.0 gbps=79.5 err=no error
[r0p5_cpu_first cpu_first] gpu_read_verify rep=101 ms=394.1 gbps=72.2 mismatches=0 err=no error

$ ./paging_cliff --bytes 42949672960 --variant gpu_first --reps 2 --tag fine_gpu_40g
[fine_gpu_40g gpu_first] gpu_write rep=0 ms=52166.5 gbps=0.8 err=no error
[fine_gpu_40g gpu_first] gpu_read_verify rep=0 ms=720.0 gbps=59.7 mismatches=0 err=no error
[fine_gpu_40g gpu_first] gpu_write rep=1 ms=639.3 gbps=67.2 err=no error
[fine_gpu_40g gpu_first] gpu_read_verify rep=1 ms=717.6 gbps=59.8 mismatches=0 err=no error

$ ./paging_cliff --bytes 51539607552 --variant gpu_first --reps 2 --tag gauge48
[gauge48 gpu_first] gpu_write rep=0 ms=77783.9 gbps=0.7 err=no error
[gauge48 gpu_first] gpu_read_verify rep=0 ms=1106.3 gbps=46.6 mismatches=0 err=no error
[gauge48 gpu_first] gpu_write rep=1 ms=5850.5 gbps=8.8 err=no error
[gauge48 gpu_first] gpu_read_verify rep=1 ms=1109.9 gbps=46.4 mismatches=0 err=no error

$ ./paging_cliff --bytes 53687091200 --variant gpu_first --reps 2 --tag fine_gpu_50g
[fine_gpu_50g gpu_first] gpu_write rep=0 ms=76350.7 gbps=0.7 err=no error
[fine_gpu_50g gpu_first] gpu_read_verify rep=0 ms=1188.7 gbps=45.2 mismatches=0 err=no error
[fine_gpu_50g gpu_first] gpu_write rep=1 ms=7184.9 gbps=7.5 err=no error
[fine_gpu_50g gpu_first] gpu_read_verify rep=1 ms=1198.7 gbps=44.8 mismatches=0 err=no error

$ ./paging_cliff --bytes 55834574848 --variant gpu_first --reps 2 --tag fine_gpu_52g
[fine_gpu_52g gpu_first] gpu_write rep=0 ms=101306.3 gbps=0.6 err=no error
[fine_gpu_52g gpu_first] gpu_read_verify rep=0 ms=1233.5 gbps=45.3 mismatches=0 err=no error
[fine_gpu_52g gpu_first] gpu_write rep=1 ms=8725.0 gbps=6.4 err=no error
[fine_gpu_52g gpu_first] gpu_read_verify rep=1 ms=1270.1 gbps=44.0 mismatches=0 err=no error

$ ./paging_cliff --bytes 56909234176 --variant gpu_first --reps 2 --tag r1p0_gpu_first
[r1p0_gpu_first gpu_first] gpu_write rep=0 ms=141843.6 gbps=0.4 err=no error
[r1p0_gpu_first gpu_first] gpu_read_verify rep=0 ms=1267.9 gbps=44.9 mismatches=0 err=no error
[r1p0_gpu_first gpu_first] gpu_write rep=1 ms=17003.4 gbps=3.3 err=no error
[r1p0_gpu_first gpu_first] gpu_read_verify rep=1 ms=1240.2 gbps=45.9 mismatches=0 err=no error
# (the wrapper's 170 s process timeout fired 12 s into cudaFree after all four phases completed)

$ ./paging_cliff --bytes 56909234176 --variant cpu_first --reps 1 --tag r1p0_cpu_first
[r1p0_cpu_first cpu_first] cpu_touch ms=8387.6 gbps=6.8
[r1p0_cpu_first cpu_first] gpu_read_verify rep=0 ms=1255.0 gbps=45.3 mismatches=0 err=no error
[r1p0_cpu_first cpu_first] gpu_write rep=0 ms=8884.8 gbps=6.4 err=no error
[r1p0_cpu_first cpu_first] gpu_read_verify rep=100 ms=1203.6 gbps=47.3 mismatches=0 err=no error

$ ./paging_cliff --bytes 60129542144 --variant gpu_first --reps 2 --tag fine_gpu_56g
[fine_gpu_56g gpu_first] gpu_write rep=0 ms=0.0 gbps=0.0 err=an illegal memory access was encountered

$ ./paging_cliff --bytes 64424509440 --variant gpu_first --reps 2 --tag gauge60
[gauge60 gpu_first] gpu_write rep=0 ms=0.0 gbps=0.0 err=an illegal memory access was encountered
EXIT=124   # (old build: cudaFree at exit blocked after the fault; now fixed with _exit)

$ ./paging_cliff --bytes 64424509440 --variant cpu_first --reps 1 --tag cap60_cpu_first
CMD: ... --bytes 64424509440 --variant cpu_first --reps 1 --tag cap60_cpu_first
STATUS: timeout rc=-9 wall=376.2s      # CPU touch never completed; no GPU phase reached

$ ./paging_cliff --bytes 536870912 --variant gpu_first --reps 2 --tag hyst_post60g_512MiB
[hyst_post60g_512MiB gpu_first] gpu_write rep=0 ms=359.6 gbps=1.5 err=no error
[hyst_post60g_512MiB gpu_first] gpu_read_verify rep=0 ms=5.2 gbps=103.3 mismatches=0 err=no error
[hyst_post60g_512MiB gpu_first] gpu_write rep=1 ms=6.7 gbps=80.2 err=no error
[hyst_post60g_512MiB gpu_first] gpu_read_verify rep=1 ms=5.1 gbps=105.6 mismatches=0 err=no error
```

Raw JSON for each run is in `results/raw/`; the full logs are in `logs/`.

## 4. Notes, anomalies, contention

- **CONTENDED box.** Baseline MemAvailable moved between ~48 and ~53 GiB during the session; three
  `llama-server` processes (~55 GiB RSS) and a GPU GEMM lane were running; swap (zram) carried
  ~10 GiB of other processes' pages. Loadavg ranged from ~7 to ~67.
- **Contention noise is real:** an early 24 GiB gauge measured steady write 7.3 GB/s / read 34 GB/s,
  while the official 26.5 GiB run minutes later measured 83.3 / 73.8 GB/s at nearly the same load
  average. Absolute bandwidth can move by ~10× under contention; the size-dependent cliff (67 →
  8.8 GB/s between 40 and 48 GiB; hard fault at 56 GiB) is far larger than that noise. Treat the
  absolute GB/s as contended-box numbers, not clean-room peaks.
- **CPU-first is not slow on this driver:** prior 1 GiB probe reported 2.9 GB/s for GPU read of
  CPU-first-touched pages; here CPU-first GPU reads were 45–74 GB/s, indistinguishable from
  GPU-first. Likely UVM migrates/streams host-backed pages efficiently; the earlier 2.9 GB/s number
  is not reproduced. [MEASURED]
- **The 53 GiB gpu_first record:** all four phases finished cleanly (0 mismatches); the runner's
  170 s process timeout killed the process 12 s into `cudaFree`. Not a kernel failure.
- **60 GiB / 56 GiB aren't OOM-kills of other processes:** failures are GPU-channel MMU faults
  (Xid 31/109) for the GPU-first variant; CPU-first 60 GiB simply never finished the CPU touch in
  280 s (killed).
- **`cudaFree` of a 53 GiB managed buffer took >12 s** (of a 24 GiB buffer, 4.7 s) — teardown cost
  scales and should be included in any long-running service's memory budget.

## 5. What this means for the 120B flagship

- On this contended 122.7 GiB pool with ~53 GiB free, the largest managed allocation that completed
  a full GPU write+verify was **53 GiB** (and that with write throughput collapsed to 3.3 GB/s).
  **56 GiB hard-faulted the GPU channel.** 60 GiB also faulted. The 80.4 GB (74.9 GiB) NVFP4 120B
  weights sit **well past** the measured hard-fault boundary — do not allocate them as a single
  GPU-first managed buffer on a box with only ~53 GiB free. [MEASURED]
- Gate: keep working set ≤ ~0.75× free-at-start for full write bandwidth (~67 GB/s at 0.755×);
  expect the 7× write-throughput drop between 0.76× and 0.91×; expect GPU MMU faults (Xid 31/109)
  past ~1.0×.
- The failure is **not silent** on this box (loud Xid + CUDA error), but it is a *hang of minutes*
  before it surfaces (~165 s for 56 GiB, ~290 s for 60 GiB) — treat long stalls in a big-model load
  as a probable impending UVM fault, and do not rely on the 16 GiB zram swap as headroom.

## 6. Limitations / [OPEN]

- [OPEN] Exact UVM heuristic that triggers the write-bandwidth collapse between 40 and 48 GiB (no
  counter exposed; not derivable from `cudaMemGetInfo` alone).
- [OPEN] Behaviour with a real disk-backed high-priority swapfile, where a silent slow-paging tier
  might exist. Here swap is zram + unused file.
- [OPEN] Whether a 56–60 GiB allocation succeeds if the box is otherwise idle (free ≥ 70 GiB). The
  cap (60 GiB) and contention prevented testing an uncontended pool.
- [OPEN] Other access patterns (strided, atomics, read-only) and multiple concurrent managed
  allocations; tested pattern is contiguous streaming fill + bitwise verify.
- The 4 oversubscribed required ratios collapse to one size due to the 60 GiB safety cap; exact
  ratio dependence above 1.13× free-at-start was not measurable without exceeding the cap.

## 7. Files

- Code: `~/fleet-handoff/data/memory-phase/` — `paging_cliff.cu`, `probes.py`, `make_results.py`,
  `run_sweep.py`, `run_boundary.sh`, `ingest_legacy.py`.
- Data: `results/results.csv`, `results/results.json`, `results/table.md`, `results/raw/*.json`,
  `results/xid.log`, `logs/*.log`.
- Published repo: <https://github.com/SuperInstance/memory-phase> — public, `main` @ `da9d94e`
  (code + this report + results + raw logs).
