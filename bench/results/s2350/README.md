# #2350: Gemma 4 E4B per-layer-input projection [256 → 2560] on the RTX 4090

This issue came from `bench/results/s2102/base/`. Those profiles were taken on a main from before #2101 (66c94d782), which moved this projection
onto the K-split decode form with one slice where the decode form's tiles fill half the SMs (`NativeF16DecodeFills`). On main at 3d4c597f
(fedora-ws, RTX 4090), the projection runs `native 1 slices` with the row-scale undo in its store. No `gemm_cm2` and no `f16_range_unscale`
launch runs. No code change was needed.

Run: `ROWS=64 DEPTH=1792` and `ROWS=16 DEPTH=4096` with `ONLY=sl bench/results/s1943/profile.sh e4b-fp8 gemma-4-E4B-it-FP8-dynamic`.
BatchBench comes from sharplight-server 54024d70, built with `-p:SharplightSource=local`.

| per layer, profiled (sum / 840 launches) | 64 rows | 16 rows |
|---|---:|---:|
| #2102 base (pre-#2101): gemm_cm2 + f16_range_unscale | 6.8 + 3.1 µs | 4.7 + 3.1 µs |
| main: gemm_f16_native, 1 slice | 4.1 µs | 4.0 µs |

Per step, profiled: 42 × (9.9 → 4.1) µs ≈ -0.24 ms at 64 rows and 42 × (7.8 → 4.0) µs ≈ -0.16 ms at 16 rows. The unprofiled step times are in `sl_*.txt`.

`NativeF16DecodeSlicesTests` (6 tests, it asserts that no gemm_cm2 launch runs) passes on the RTX 4090. The rest of the per-layer-input
work (gate input `to_f16_ranged`, the gate copy's `f16_range_fixup`) is #2362.
