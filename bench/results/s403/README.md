# Benchmarks section 158.7 (#403): Q8_0 single rows on Vulkan, int-dot (default) against f32, RTX 4090

- `run.sh`: the benchmark loop (order of the two forms alternates per round). `raw/<model>_ri{0,4}_q{0,1}_r<round>.txt`: BatchBench,
  `q0` = int-dot, `q1` = f32 (`--exact-q8 1`), `ri` = `SHARPLIGHT_ROW_INVARIANT`. `raw/<model>_prof_ri4_q*.txt`: profiled.
  `raw/raon_spec_*`: SpecBench, Raon-1-nano Q8_0 MTP.
- `tests/`: test logs (home directory shortened to `~`).
