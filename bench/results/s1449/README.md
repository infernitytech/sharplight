# s1449 raw output (docs/benchmarks/1449.md)

- `serve_r1/`, `serve_r2/`: `MODELS=gpt-oss-20b bench/s234_gate.sh serve` (r2 with `ENGINES="vllm sharplight"`), RTX 4090, MAX_LOAD=40.
- `ab_{new,old}_{1,2}/`: `bench/s16_serve.sh sharplight` at 64 streams, alternated; `old` = `--toggle SHARPLIGHT_NATIVE_MMQ=0`.
- `profile/`: BatchBench `--slots 64 --ctx 512 --depth 256 --sizes 64 --text --profile 64`: `before` (main), `after` (this branch),
  the experiments on the way (`sk64` SHARPLIGHT_SKINNY_MAX_ROWS=64 on main, `cm2cfg_2-8-2-2` SHARPLIGHT_GEMM2_CFG64=2,8,2,2 on main,
  `rep64` K % 64 repack only, `rep64mmq` that with SHARPLIGHT_MMQ=q8_0).
- `harness/bw.cu`: the read-bandwidth probe (953 GB/s on the RTX 4090).
