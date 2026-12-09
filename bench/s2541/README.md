# #2541: key ranges of Metal's decode attention for single rows at head size 64 (Mac mini M6)

Tools behind docs/benchmarks/2541.md, next to `bench/s2465` (`watt.sh`, `ab.py`: rotated A/B with watts).

| file | what |
| --- | --- |
| `prof.sh` | decode attention per layer (fastest and mean launch) from the model's per-launch profile, for one set of switches |
| `rows.sh` | wall ms per decode step of N rows by depth band (`bench/PplBench --chunk N --prefill-only`); build `bench/PplBench` first |

```bash
M=~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf
QUIET=85 python3 bench/s2465/ab.py $M 4096 3 before=SHARPLIGHT_ATTN_DECODE_ROW_WAVE=0 now=
bench/s2541/prof.sh $M w1 4096 SHARPLIGHT_ATTN_DECODE_WAVE=1
QUIET=85 bench/s2541/rows.sh $M def 4 8704
```

What to know:

- Switches: `SHARPLIGHT_ATTN_DECODE_WAVE=n` / `SHARPLIGHT_ATTN_DECODE_FEW_WAVE=n` (workgroups per GPU core of the single / few-row form),
  `SHARPLIGHT_ATTN_DECODE_ROW_WAVE=wg[,longWg[,keys]]` (single-row targets in workgroups, `0`: off). Unlike `SHARPLIGHT_ATTN_DECODE_CFG`
  they leave the configured target of the larger launches alone.
- Call the scripts from bash: zsh does not split `$arm` into label and switches, and the run silently measures the default.
- The profile does not show what the A/B shows here: the launch time per layer is level between the splits, the tok/s follow the
  GPU's performance state. Decide by the rotated A/B and read its state column.
- 8-row steps of a single sequence run flash attention on Metal (from 8 rows per run), not `decode`: use 2-7 rows for the decode kernel.
