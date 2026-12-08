# #2435: where a long Metal prefill's wall time goes (Mac mini M6)

Tools behind docs/benchmarks/2435.md. They answer "is the time between the kernel sum and the wall clock host time, idle GPU or a
slower GPU?" for Sharplight and put mlx-lm beside it in the same GPU power state.

| file | what |
| --- | --- |
| `gpu_power.c` | samples the GPU's watts and performance states (P1-P15 residency) through IOReport, without root; timestamps on the uptime clock of Metal's `GPUStartTime` |
| `power_summary.py` | summary / timeline of a `gpu_power --states` log |
| `cb_passes.py` | per-pass table from a `SHARPLIGHT_MTL_CB_LOG=1` log: wall, GPU time, idle GPU between passes, host time, commit → start, end → wake-up |
| `mlx_passes.py` | mlx-lm's time per 2,048-row pass over consecutive 16K prefills |
| `ab.sh` | Sharplight and mlx-lm alternated on one checkpoint with the same run on both sides (1 untimed + 3 timed prefills back to back), power and memory recorded; `COOL=<s>` idles before each run |
| `tg_order.swift` | the order in which the GPU starts the threadgroups of a dispatch (the M6: y-fastest, two grid columns at a time); `tg_order W H [spin] [depth] [threads] [--quiet]` also prints the distance from the start index `(x * D + z) * H + y` and how many groups run at once (#2444) |

```bash
clang -O2 -o /tmp/gpu_power bench/s2435/gpu_power.c -framework CoreFoundation -lIOReport
/tmp/gpu_power 500 --states > pw.txt &          # beside any GPU run
SHARPLIGHT_MTL_CB_LOG=1 sharplight <model> --provider metal --bench 16384 --ctx 16512 --batch 2048 2> cb.err
python3 bench/s2435/cb_passes.py cb.err          # per prefill: wall / GPU / idle / host, GPU ms per pass
python3 bench/s2435/power_summary.py pw.txt --timeline
COOL=0 bench/s2435/ab.sh ~/models/s2236/Qwen3-8B-4bit q8b 2    # both engines, same run, alternated
swiftc -O bench/s2435/tg_order.swift -o /tmp/tg_order && /tmp/tg_order 40 16
```

What to know before comparing numbers on this machine:

- The M6 GPU holds its top state (P13, ~26.7 W) for roughly 20 s of full load from idle, then steps down to P10-P11 (~20.5 W) and
  the same pass takes 8-10 % longer. A measurement's place in a sequence of runs decides which state it sees. `thermal` (the system's
  thermal pressure level) stays 0 throughout: no warning is raised.
- A decode run at depth draws ~9 W (P7-P8; memory-bound and no faster in a higher state: `bench/s2445`): 64 decode steps between two prefills are a rest. `bench/s2236/mlx_bench.py` decodes
  after every timed prefill, `sharplight --bench` runs its timed prefills back to back.
- Compare engines alternated and with the same run on both sides (`ab.sh`), or per-kernel sums taken in the same minutes.
