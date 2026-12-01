# #622: pinning the CPU pool's workers on the EPYC 7663 (benchmarks §285.1)

`SHARPLIGHT_CPU_PIN=0|core|cache` (`CpuAffinity`), interleaved runs on 68a2a82ba96a (cgroup quota 47.6 CPUs, so 48 threads by default).

- `onerow.sh` / `onerow.txt`: `CodebookMatMulTests.OneRowTime` (best / median of 50 products per shape) at 48 and 28 threads, three
  rounds; workers taken round robin over the CCDs (the kept order).
- `ab.sh` / `ab.txt`: TinyLlama AQLM 1x16 CLI decode (§245.1) and its dense path at 48 (6 rounds) and 28 threads (3 rounds), round-robin order.
- `ab-contended.txt`: the same while another container's 64-thread torch job shared the quota (decode fell from ~46 to 7-17 tok/s); lines
  1-10 were taken before it started.
- `packed/`: the first round with workers packed by CCD (cores 1-6 of CCD 0, then CCD 1, ...); `packed/summary.py` reads it.
- `summary.py [ab file]`: ranges over the rounds.
