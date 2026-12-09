# #2465: GPU power of Metal decode per launch class, and the `q4_1_g64` run step (Mac mini M6)

Tools behind docs/benchmarks/2465.md. #2445 found Sharplight's decode drawing 1.6-2.1x mlx-lm's GPU power at the same memory-bound
speed; these tools split the power by launch class and compare kernel forms with watts beside tok/s. They build on `bench/s2435`
(`gpu_power.c`, `SHARPLIGHT_MTL_CB_LOG=1`) and `bench/s2445` (`steps.py`, `gov_join.py`, `mlx_decode.py`).

| file | what |
| --- | --- |
| `watt.sh` | one decode measurement (`--bench N`, 3 runs of 256 steps) with the power log beside it: tok/s, GPU ms per step, watts, state |
| `ab.py` | rotated A/B of `watt.sh` arms (`<arm>=<SHARPLIGHT_* switches>`): rounds and medians of tok/s, watts, joule per token, as Markdown |
| `klass.swift` | runs one dumped Sharplight kernel (`SHARPLIGHT_MTL_DUMP_SOURCE`) alone in a sustained loop of decode-like command buffers |
| `classes.sh` | the weight launch classes of Qwen3-4B's decode step through `klass`, joined with the power log: watts and GB/s per class |

```bash
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2465; M=~/models/s2236/Qwen3-4B-4bit
bench/s2465/watt.sh $M base 0 SHARPLIGHT_MTL_MV_G64_SUB=0          # depth 0; any SHARPLIGHT_* switch as NAME=VALUE
python3 bench/s2465/ab.py $M 16384 3 groups=SHARPLIGHT_MTL_MV_G64_SUB=0 runs=SHARPLIGHT_MTL_MV_G64_SUB=1 sums=
# per launch class: dump the kernels of the form, then run each alone
SHARPLIGHT_MTL_DUMP_SOURCE=$S/msl SHARPLIGHT_BENCH_PREFILL_REPEATS=0 SHARPLIGHT_BENCH_STEPS=4 python3 tools/gpu_lock.py -- \
  sharplight $M --provider metal --bench 1 --ctx 256 --batch 2048
bench/s2465/classes.sh $S/msl sums
```

What to know:

- `classes.sh` finds the kernels by their shape constants and assumes the default layout (8 SIMD-groups per row, 2 rows per workgroup
  for single matrices, 1 for the dual gate / up): with `SHARPLIGHT_MTL_MV_SK_SG` or `SHARPLIGHT_MV_ROWS` set the threadgroup counts in it
  are wrong (the q / k / v launch then reads past its rows and reports nonsense).
- `klass` fills weights with a fixed scale and offset and random codes (`g64:`; `q4k:` / `q6k:` ggml Q4_K / Q6_K super-blocks with random
  scales and codes, #2474 — `bench/s2474/classes.sh` is the class list of the Q4_K_M file; `q5k:` Q5_K, #2476, `bench/s2476/classes.sh`; `q8g:` / `q6g:` `q8_1_g64` / `q6_1_g64` blocks, #2486, `bench/s2486/classes.sh <dump dir> <label> <8|6>`), activations with random floats. Its GPU ms per launch match the
  per-launch profile of the model (gate / up 188 µs, logits 1.45 ms), so the loop is the model's launch, not a stand-in.
- Decode attention is not in `classes.sh`; `bench/s2473/attention.sh` runs it alone (#2473: klass builds the run-time table and the f16
  K / V caches, fields `u32s:` and `f16:`, and takes a 3-D grid `<x>x<y>x<z>`).
- `QKV_GROUPS` sets the q / k / v launch's threadgroups for `classes.sh` where a switch changed them (1536 with 4 SIMD-groups per row).
- `QUIET=85` (`watt.sh`, so `ab.py` too; #2479) waits until the CPUs are 85 % idle before each run: other slots' builds and tests
  cost a decode run up to 20 % of its tok/s. It does not see a build that starts during the run — read the rounds.
- A decode run at depth 0 lasts 4 s at 256 steps x 3 runs: 30-40 power samples. `steps.py` joins the warm-up step and the runs at depth 0.
