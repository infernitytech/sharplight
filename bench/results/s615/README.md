# #615: CPU parallel loops on the EPYC 7663 (benchmarks §284)

- `loop-old.txt` / `loop-new.txt`: `CpuParallelTests.LoopOverheadTime` (`SHARPLIGHT_BENCH=1 SHARPLIGHT_CPU_THREADS=48|112`) with the
  per-claim completion add (main before #615) and with one add per range.
- `ab.sh` / `ab.txt`: TinyLlama AQLM 1x16 and its dense path, decode at 48 / 112 threads; `X_OLD=1` selected the per-claim add in a
  temporary build (the switch is not in the code, so on later builds both arms are the same).
- `threads.txt`: the same CLI run at 14 / 21 / 28 / 48 threads.
