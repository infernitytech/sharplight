Raw results of #2425 (docs/benchmarks/2425.md), Mac mini M6, 2026-12-08, Sharplight 091a02ee8 + the #2425 change.

- `run_on/`: bench/s2236/run.sh, MODELS="qwen17b qwen4b qwen8b" ROWS=mlx-4bit, Sharplight (register form) and mlx-lm, two passes, quality gate.
- `run_off/`: one pass of Sharplight with SHARPLIGHT_ATTN_FM_REG=0, right after each model's `run_on`.
- `profile/`: bench/s2236/sharplight_profile.sh (Qwen3-1.7B at 10,240 / 2,048 tokens, Qwen3-4B at 16,384 / 2,048; on / off).
- `standalone.txt`: bench/s2425/fm_reg.swift and mlx_kernel.swift.
