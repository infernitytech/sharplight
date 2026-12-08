Raw results of #2426 (docs/benchmarks/2426.md), Mac mini M6, 2026-12-08, Sharplight eea05b5e3 + the #2426 change.

- `ab_qwen17b.tsv`, `ab_qwen4b.tsv`: bench/s2426/ab.sh, 4 rounds (label, N, side, round, prefill tok/s, decode tok/s, load average;
  N = 1 is decode at depth 0, its prefill column means nothing).
- `prof_qwen17b_{on,off}{,2}_2048.txt`: bench/s2236/sharplight_profile.sh, Qwen3-1.7B, one 2,048-row pass, switches on / off, twice.
