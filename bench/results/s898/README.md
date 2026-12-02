# #898 (benchmarks.md §311): stream-K on fewer blocks on the 82-SM RTX PRO 4500, f16 and FP8

RTX PRO 4500 Blackwell (82 SMs), CUDA, 68a2a82ba96a.

- `sweep.sh <out> "K,N;..." rows...` — #559's sweep (`BenchTests.MatMulPrefill`, GPU µs: sum of per-launch minima of 100 runs) per arm
  (`ARMS="label=ENV,ENV ..."`, `TYPES=f8e4m3_b128` for FP8); output paths are relative to the caller. `tab2.py <files>` tabulates
  the min over the files per arm in µs, computed from the TFLOP/s column (0.1 µs instead of the ms column's 1 µs), plus the ratio of the 2nd arm to the 1st.
- f16: `f16_p1.txt`, `f16_p2.txt` (old = `SHARPLIGHT_STREAM_K_FEWER=0`, new = main, cm2 = `SHARPLIGHT_LIBRARY_GEMM_MIN_ROWS=100000`; 12 shapes x 7 rows),
  `f16_check.txt` (old / new interleaved in both orders, 3 passes each, on the cells that looked slower).
- FP8: `fp8.txt` (old = `SHARPLIGHT_STREAM_K_FEWER_FP8=0`, new = `=1` with the f16 fixup 2 + blocks per tile; 3 passes in each order),
  `fp8_edge.txt` (the short-K cells [2048 → 512] / [2048 → 768] at 384-896 rows), `fp8_final.txt` (the kept rule: fixup 2 + 2 x blocks per tile).
- `fp8model.py <sms>` replays the FP8 tile-height / stream-K / block choice (`NativeFp8TileRows`, `NativeFp8StreamK`, `StreamKBlocks`) and lists
  the cells where fewer blocks change it (`PER` = fixup steps per block sharing a tile).
