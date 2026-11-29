# Benchmarks section 129.7 (#175): the Q8_0 int-dot matvec at 3-4 rows on CUDA (RTX 4090), after #4

- `ab.sh`: alternated BatchBench A/B (default / cap2 / cap8 / cap8shared, see the script header).
- `steps.txt`: 3 rounds on a 20-block cut of Qwen3-14B Q8_0 (`tools/truncate-gguf-remote.py ~/models/gguf/Qwen3-14B main Qwen3-14B-Q8_0.gguf q14-20l.gguf 20`;
  the full 15.7 GB model did not fit next to the ~12 GB other processes held on the shared GPU 0).
- `summary.md`: `../s129/summ.py steps.txt` (median over rounds of the GPU minimum per step, ms).
