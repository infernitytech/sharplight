# #559 (benchmarks.md §309): f16 GEMM stream-K on fewer blocks than SMs

RTX PRO 6000 Blackwell Max-Q (188 SMs), CUDA, fedora-blackwell.

- `sweep.sh <out> "K,N;..." rows...` — `BenchTests.MatMulPrefill` (f16 weights, GPU µs: sum of per-launch minima of 100 runs) per arm
  (`ARMS="label=ENV,ENV ..."`). `tab.py <files>` tabulates.
  - `s1.txt`: `native` (main) vs `cm2` (`SHARPLIGHT_LIBRARY_GEMM_MIN_ROWS=100000`), before any change.
  - `s2.txt`, `s3.txt`: prototype arms with a fixed minimum of K steps per block (`m2` .. `m16`, a switch that no longer exists);
    `model.py s3.txt` replays the prototype's configuration / block choice per row. The fixup fit (2 + blocks per tile) comes from these.
  - `s4.txt`: the final rule (`new`) against `old` (`SHARPLIGHT_STREAM_K_FEWER=0`) and `cm2`, 12 shapes x 7 row counts.
- `giga.sh` — GigaAM encoder passes, `GigaAmParityTests.EncoderMatchesReference` with the timing loop of #455's `exp455.patch`
  (artifact `logs/issue-455-gigaam-precision.tar.gz`; 60 runs, mean of the last 50 / min, wall ms) and `XMARK` also skipping the
  multilingual CPU cases. `gigaam.txt`: arms in run order old, new, cm600, never, new2, old2.
- `llm.sh` — BatchBench `--mixed` steps (32 slots at depth 256, greedy, `--text`), Llama-3.1-8B-Instruct (bf16 safetensors) and
  Qwen3-8B (bf16 safetensors); `llama*_*.txt` / `qwen_*.txt` hold the tables (arms in the order of the file names' run: llama old, new;
  llama2 new, old; qwen old, new, new2, old2).
