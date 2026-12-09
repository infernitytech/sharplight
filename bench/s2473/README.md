# #2473: GPU power of Metal decode attention alone, and the levers of the rest of the gap to mlx-lm (Mac mini M6)

Tools behind docs/benchmarks/2473.md; they build on `bench/s2465` (`watt.sh`, `ab.py`, `klass.swift`, `classes.sh`), `bench/s2445` and
`bench/s2435`.

| file | what |
| --- | --- |
| `attention.sh` | Qwen3-4B's decode attention launch (`attention.slang:decode`, 32 query heads on 8 KV heads of 128, f16 K / V) alone in a sustained loop of `bench/s2465/klass.swift` at the given key counts, joined with the power log: ms per launch, GB/s over the K / V bytes, watts, state |

```bash
S=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s2473; M=~/models/s2236/Qwen3-4B-4bit
# dump the kernels of a form (the decode attention is compiled with the model, any depth), then run the attention launch alone
SHARPLIGHT_ATTN_DECODE_MACROS=DEC_R=2 SHARPLIGHT_MTL_DUMP_SOURCE=$S/msl_r2 SHARPLIGHT_BENCH_PREFILL_REPEATS=0 SHARPLIGHT_BENCH_STEPS=4 \
  python3 tools/gpu_lock.py -- sharplight $M --provider metal --bench 1 --ctx 256 --batch 2048
bench/s2473/attention.sh $S/msl_r2 r2 16384 4096
# the model with watts beside tok/s, arms rotated
python3 bench/s2465/ab.py $M 16384 3 before=SHARPLIGHT_MTL_MV_G64_SUB=2 now= rows2=SHARPLIGHT_ATTN_DECODE_MACROS=DEC_R=2
```

What to know:

- The loop's launch takes the time of the model's attention launch at that depth (0.47 ms at 16,384 keys = 17.0 ms over 36 layers), so
  it is the model's launch. Alone it runs at P8-P9, in the model's step at P7.2-P7.3: read the differences between forms from the loop
  and the watts of the step from `ab.py`.
- The grid is 8 workgroups (KV heads) x 1 row x `SPLITS` key ranges (6: the M6's wave of 48 workgroups); the kernel computes its own
  split count from the run-time table (`n_past = keys - 1`) and ranges beyond it exit.
- `SHARPLIGHT_ATTN_DECODE_MACROS=NAME=value,...` passes macros to the decode attention kernels; `KLANES` and `DEC_R` replace the
  lowering's lanes per key row and rows per lane group and batch (the derived macros follow).
- #2479: Metal's default takes two rows per batch in ranges of 512 keys and more (`DEC_LONG_R` / `DEC_LONG_KEYS`);
  `SHARPLIGHT_ATTN_DECODE_MACROS=DEC_LONG_R=1` is the one-row kernel, `DEC_LONG_KEYS=0` the long form in every range. The loop re-reads
  cached keys, so below ~1,000 keys it does not show the model's launch time (docs/benchmarks/2479.md §1).
