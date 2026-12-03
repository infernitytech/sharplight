# #1107 routing-tile sweep (docs/benchmarks.md section 344)

BatchBench profiles of Qwen3-30B-A3B-NVFP4 with the grouped FP4 GEMM's routing tile fixed by a temporary override (`SL_TMP_F4TILE=<rows>`
in `NativeFp4MoeTileRows`, not committed). The file name gives the tile:

* `p_t<tile>.txt`: 2,048-row prompt step (8 x 256), `prompt.sh`.
* `m_<mixed spec>_<tile>.txt`: prompt steps (`mixed.sh <tag> <batch> <spec>`). `m_256_*` is `0+32x8` and `m_384_*` is `0+48x8`.
* `d_<rows>_<tile>.txt`: decode steps at <rows> sequences 256 tokens deep (`decode.sh`).
* `d_16_old0.txt` / `d_16_old1.txt`: the 16-row decode step with the down projection on the FP4 GEMM (#1107) / on the previous path.

The scripts write to `/tmp/sharplight/s1107/`; run them from the repository root.
