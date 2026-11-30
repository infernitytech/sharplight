# §187 raw data (#216)

`q0-*`: `SHARPLIGHT_NATIVE_MMQ_DUAL_Q8=0` (the down projection quantizes y itself), `q1-*`: the dual store writes the q8_1 rows.
Command per directory: `SHARPLIGHT_NATIVE_MMQ_DUAL_Q8=$q LENS="512 2048 8192" bench/s74_feed.sh <dir> qwen3-8b ~/models/gguf/feed/Qwen3-8B-Q4_K_M.gguf cuda sharplight`
(order q0-r1, q1-r1, q0-r2, q1-r2). Kernel numbers: `bench/s216_mmq/bench_mmq.cu` (commands in docs/benchmarks.md §187).
