# #2443 raw results (docs/benchmarks/2443.md)

- `before.patch`: the "before" engine = main 147ab66d1 with this one-line revert of #2442's `Qwen35HfMapping.ReorderCols` (worktree, both
  BatchBench / PplBench / CLI built against it); "after" = main 147ab66d1 unchanged. Server: sharplight-server main 4dd1c03f, `-p:SharplightSource=local`.
- `ab.sh` + `ab/`: interleaved BatchBench rounds (unprofiled 16 / 64 rows, then `--profile 16` and `--profile 64`), `ab/order.txt`; round 4 unprofiled only.
  `python3 -I sum.py ab/*_prof16_r*.txt` (per-launch [6144→5120] figures), `python3 -I sum.py --steps ab/*_r?.txt` (step rows).
- `prof/`: the first exploratory 16-row profiles with `--dump-tokens` (the token dumps differ between two runs of the same build).
- `text/`: CLI greedy texts (`--chat -n 256`, prompts in `prompts.txt`), toggles in the file names.
- `ppl/`: PplBench wikitext-2 test, `--seq 512 --tokens 8192 --chunk 16|64|512`, `compare.txt` = `--compare ... --score-from 256`.
