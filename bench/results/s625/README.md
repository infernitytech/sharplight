# #625: pinning the CPU pool's workers on the 2-CCD Ryzen 9 9950X (benchmarks §285.2)

fedora-blackwell (16 cores / 32 threads, no CPU quota, amd-pstate `powersave` governor), shared with another agent's GPU benchmarks
and builds. Run from the repository root.

- `onerow.txt`: `../s622/onerow.sh 3 16 32`; `ab.txt`: `../s622/ab.sh 6 16 32` (TinyLlama AQLM 1x16 and its dense path).
- `kq.sh` / `kq.txt`: Qwen3-0.6B Q8_0, 9 rounds at 16 and 32 threads, variant order rotated.
- `fg.py` / `fg.txt`: 10 rounds of all models with the CPUs used by other processes measured per run (`foreign=`); the cutoff
  quiet < 2 was set before the runs. Added after the first three files because their slow runs coincided with other jobs and loadavg
  cannot tell those apart. `fg.py --summary fg.txt`.
- `summary.py [ab.txt|kq.txt]`: ranges over the rounds of the first three.
