| tag | role | ratio | variant | GiB | status | ok | swap_free_before GiB | alloc ms | CPU touch GB/s | write first GB/s | write steady GB/s | read first GB/s | read steady GB/s | mismatches | wall s |
|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_512MiB | baseline |  | gpu_first | 0.50 | ok | True | 37.9 | 0.09 |  | 2.0 | 64.7 | 82.1 | 82.8 | 0 | 0.6 |
| r0p5_cpu_first | sweep | 0.5 | cpu_first | 26.50 | ok | True | 37.9 | 0.11 | 12.8 | 78.2 | 79.5 | 71.1 | 72.2 | 0 | 6.6 |
| r0p5_gpu_first | sweep | 0.5 | gpu_first | 26.50 | ok | True | 37.9 | 0.14 |  | 1.2 | 83.3 | 75.7 | 73.8 | 0 | 26.4 |
| r1p0_cpu_first | sweep | 1.0 | cpu_first | 53.00 | ok | True | 37.9 | 0.10 | 6.8 | 6.4 |  | 45.3 | 47.3 | 0 | 32.8 |
| r1p0_gpu_first | sweep | 1.0 | gpu_first | 53.00 | timeout | False | 37.4 |  |  | 0.4 | 3.3 | 44.9 | 45.9 | 0 | 173.4 |
| gauge60 | sweep | 1.13 | gpu_first | 60.00 | gpu_fault | False | 46.3 | 0.11 |  | 0.0 |  |  |  | 0 |  |
| cap60_cpu_first | sweep | 1.25 | cpu_first | 60.00 | timeout | False | 37.4 |  |  |  |  |  |  | 0 | 376.2 |
| fine_gpu_40g | fine | 0.755 | gpu_first | 40.00 | ok | True | 37.9 | 0.09 |  | 0.8 | 67.2 | 59.7 | 59.8 | 0 | 58.9 |
| gauge48 | fine | 0.905 | gpu_first | 48.00 | ok | True | 37.9 | 0.11 |  | 0.7 | 8.8 | 46.6 | 46.4 | 0 |  |
| fine_gpu_50g | fine | 0.943 | gpu_first | 50.00 | ok | True | 37.9 | 0.10 |  | 0.7 | 7.5 | 45.2 | 44.8 | 0 | 93.1 |
| fine_gpu_52g | fine | 0.981 | gpu_first | 52.00 | ok | True | 37.8 | 0.11 |  | 0.6 | 6.4 | 45.3 | 44.0 | 0 | 122.0 |
| fine_gpu_56g | fine | 1.057 | gpu_first | 56.00 | ok | False | 37.6 | 0.09 |  | 0.0 |  |  |  | 0 | 164.6 |
| hyst_r0p5_512MiB | hysteresis | 0.5 | gpu_first | 0.50 | ok | True | 37.9 | 0.08 |  | 1.7 | 71.1 | 92.3 | 97.9 | 0 | 0.6 |
| hyst_post53g_cpu_512MiB | hysteresis | 1.0 | gpu_first | 0.50 | ok | True | 37.4 | 0.08 |  | 1.5 | 74.4 | 100.7 | 82.3 | 0 | 0.7 |
| hyst_post53g_gpu_512MiB | hysteresis | 1.0 | gpu_first | 0.50 | ok | True | 37.6 | 0.07 |  | 1.5 | 79.5 | 101.1 | 97.7 | 0 | 0.7 |
| hyst_post56g_512MiB | hysteresis | 1.057 | gpu_first | 0.50 | ok | True | 37.2 | 0.10 |  | 1.6 | 77.3 | 102.5 | 103.9 | 0 | 0.9 |
| hyst_post60g_512MiB | hysteresis | 1.25 | gpu_first | 0.50 | ok | True | 37.5 | 0.07 |  | 1.5 | 80.2 | 103.3 | 105.6 | 0 | 0.7 |
