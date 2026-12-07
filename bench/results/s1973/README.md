# #1973 raw output (docs/benchmarks/1973.md)

BatchBench result rows (`| batch | first ms | dispatches | greedy wall min / median, GPU min; mean |`), RTX 5090, Qwen3-8B checkpoints.

- `fp8_64.txt`: experiment build, `X` = bits of a session-only switch: 1 multi-wave dependents with an independent prologue, 2 one-wave
  dependents after multi-wave kernels (3 = both).
- `cap.txt`: experiment build; `cap=x` old rule, `cap=0` prologue part only (the committed rule), `cap=N` / `inf` plus one-wave dependents
  after multi-wave kernels of at most N blocks.
- `final.txt`, `other.txt`: the broader rule (prologue part + after multi-wave), `W` = `SHARPLIGHT_CUDA_PDL_WAVES`.
- `final2.txt`: the committed rule, `W=1` new / `W=0` old.
- `ab.sh`: the runner (`ab.sh <checkpoint> <rows> <depth> 1 0`).
