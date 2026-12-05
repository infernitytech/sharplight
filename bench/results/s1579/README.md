# s1579 raw output (docs/benchmarks/1579.md)

- `serve_r1/`, `serve_r2/`: `MODELS=gpt-oss-20b bench/s234_gate.sh serve` (r2 with `ENGINES="vllm sharplight"`), RTX 4090, MAX_LOAD=8.
- `profile/`: `SHARPLIGHT_STEP_PROFILE` step CSVs (`steps16.csv`, `steps64.csv`; `bench/s60_steps.py`) of 2 Sharplight rounds per concurrency.
- `rps128/`, `rps256/`: `bench/s16_serve.sh sharplight` at 16 / 64 streams with `--toggle SHARPLIGHT_STEP_ROWS_PER_SEQUENCE=128|256`.
