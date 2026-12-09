Raw results of #2541 (docs/benchmarks/2541.md), Mac mini M6, 2026-12-09. Tools: bench/s2465 (`ab.py`, `watt.sh`), bench/s2541.

- `smol135_wave_ab_4096.md`, `smol135_wave_ab.md`: SmolLM2-135M Q8_0, `QUIET=85 ab.py <model> <depth> 3`, arms `def` (main before the
  change: 16 ranges), `w1` / `w2` (`SHARPLIGHT_ATTN_DECODE_WAVE=1` / `2`: 4 / 8 ranges), `cfg12` (`SHARPLIGHT_ATTN_DECODE_CFG=12,128,64`).
  Depth 0 lost rounds to the missing power sample (fixed in `ab.py` afterwards).
- `qwen25_few_wave_ab.md`: Qwen2.5-0.5B-Instruct Q4_K_M, arms `def` (6 ranges), `f4` / `f2` (`SHARPLIGHT_ATTN_DECODE_FEW_WAVE=4` / `2`:
  3 ranges / 1 range); then SmolLM2-135M at depth 3,072, and at 8,192 with 4 / 2 / 1 ranges (`w1`, `c6`, `c3`).
- `profile.txt`: `bench/s2541/prof.sh`, decode attention per layer from the per-launch profile.
- `rows.txt`: `bench/s2541/rows.sh`, 4-, 2- and 1-row steps by depth.
- `final_ab.md`: the adopted rule (`now`) against `SHARPLIGHT_ATTN_DECODE_ROW_WAVE=0` (`before`), SmolLM2-135M at six depths and
  SmolLM2-360M-Instruct Q8_0 at three, there also `r25_10` (5 ranges, 2 from 1,024 keys each), `r24` (4 ranges at every depth) and
  `r12` (`=15`: 3 ranges at every depth).
