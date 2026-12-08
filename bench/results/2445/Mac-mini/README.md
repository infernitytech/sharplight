Raw results of #2445 (docs/benchmarks/2445.md), Mac mini M6, 2026-12-08, Sharplight 3cdc6fe38, mlx-community/Qwen3-4B-4bit. Tools: bench/s2445.

- `decode16k_base.*`: `--bench 16384`, 3 decode runs, GPU power at 100 ms (`.pw`); `decode16k_base_steps.txt` is `steps.py` on it (per power
  sample: states and the steps' GPU ms). `decode_<N>.*`: `--bench 1 / 4096 / 16384`, 2 decode runs, power at a 10 ms interval.
  `steps_summary.txt`: `steps.py --summary` of all four (the `--bench 1` line joins the warm-up and both runs: no prompt pass separates them).
  The command buffer logs themselves are not kept.
- `profile_decode_16k.txt`: the decode section of `bench/s2236/sharplight_profile.sh` at 16,384 tokens, `profile_16k.pw` the power log of that
  process (the decode section is its last 5.4 s of load), `profile_kernels_16k.txt` is `kernels.py` on it.
- `gov<k>.out` / `.txt`: `gov.swift` and `gov_join.py`. `gov1`: the first version, whose burst phases slept (GPU powered down, ~130 ms idle per
  buffer — not used) and whose `stream:ahead` phase is the one reported; `gov2` / `gov3`: 1,024-word threads; `gov4_64` / `gov5`: `WORDS=64`;
  `gov4_16384`: `WORDS=16384` (16,384 threads of 64 KB: P13 and 83-95 GB/s by itself, not used in the report).
- `mlx_decode.out`: `mlx_decode.py --tg 0,4096,16384 --reps 3 --power`.
- `background_alu_slices<n>.txt`: `--bench 4096` while a second process ran `SLICES=<n> gov 400 alu:burst30`.
