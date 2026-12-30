#!/usr/bin/env bash
# Boundary + oversubscription probes for the paging-cliff experiment.
# Baseline free-at-start (official sweep start, 55575424 kB = 53.0 GiB):
#   r=0.5 -> 26.5 GiB, r=1.0 -> 53.0 GiB, r>=1.25 -> capped at 60 GiB.
set -u
cd "$(dirname "$0")"
PY=python3

echo "=== fine 50 GiB gpu_first ==="
$PY probes.py --tag fine_gpu_50g --bytes 53687091200 --variant gpu_first --reps 2 --timeout 170 --role fine --ratio 0.943
sleep 2
echo "=== fine 52 GiB gpu_first ==="
$PY probes.py --tag fine_gpu_52g --bytes 55834574848 --variant gpu_first --reps 2 --timeout 170 --role fine --ratio 0.981
sleep 3
echo "=== r=1.0 53 GiB gpu_first ==="
$PY probes.py --tag r1p0_gpu_first --bytes 56909234176 --variant gpu_first --reps 2 --timeout 170 --role sweep --ratio 1.0
sleep 4
echo "=== hysteresis after 53 GiB gpu_first ==="
$PY probes.py --tag hyst_post53g_gpu_512MiB --bytes 536870912 --variant gpu_first --reps 2 --timeout 90 --role hysteresis --ratio 1.0
sleep 3
echo "=== r=1.0 53 GiB cpu_first ==="
$PY probes.py --tag r1p0_cpu_first --bytes 56909234176 --variant cpu_first --reps 1 --timeout 230 --role sweep --ratio 1.0
sleep 4
echo "=== hysteresis after 53 GiB cpu_first ==="
$PY probes.py --tag hyst_post53g_cpu_512MiB --bytes 536870912 --variant gpu_first --reps 2 --timeout 90 --role hysteresis --ratio 1.0
sleep 3
echo "=== cap 60 GiB cpu_first (r>=1.25) ==="
$PY probes.py --tag cap60_cpu_first --bytes 64424509440 --variant cpu_first --reps 1 --timeout 280 --role sweep --ratio 1.25
sleep 5
echo "=== hysteresis after 60 GiB cpu_first ==="
$PY probes.py --tag hyst_post60g_512MiB --bytes 536870912 --variant gpu_first --reps 2 --timeout 90 --role hysteresis --ratio 1.25
echo "=== DONE ==="
free -g
