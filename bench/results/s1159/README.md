# #1159: Qwen3-30B-A3B-NVFP4 16-stream "regression" bisect (docs/benchmarks.md section 343)

RTX PRO 6000 Blackwell Max-Q (fedora-blackwell), 2026-12-03. Builds: `good` = 54747867d (section 333), `bad` = 00feace49, `main` =
84ed972a6, `i1107` = origin/issue-1107 (28015c8f3), `base` = i1107 with GraphLowerer.Moe.cs and GraphLowerer.Fp4Gemm.cs from main,
`i1107old` = i1107 with only GraphLowerer.Moe.cs from main (what section 346.1's "old path" switch amounts to).

* `serve_nvfp4/`: `bench/s234_gate.sh serve serve_nvfp4` on main against vLLM 0.33 (`--gpu-memory-utilization 0.6 --linear-backend
  cutlass --moe-backend cutlass`), `MAX_LOAD=16`. Process names other than the engines' replaced by `other`.
* `serve_ab/<build>.<time>/`: `ab.sh` (`s16_serve.sh` with one build, rounds as named in the JSON, `TEXT_CHECK=0`), builds alternated;
  `*_nat1` with `NATURAL=1`. The JSONs from 04:25 on carry `out_distinct_chunks_mean`.
* `serve_early/`: the first unalternated passes (no diversity field); `main_r3` / `bad_r3` / `bad_r` fell into a slow window
  (03:52-03:58) that hit both builds alike.
* `serve_8b/`: `ab2.sh`, Qwen3-8B-NVFP4 / Qwen3-8B-FP8 at 16 streams, good vs main alternated.
* `batchbench/`: BatchBench outputs. `{main,i1107}_{1,2}` decode at 16 / 64 rows (slots 64); `*_s16` slots 16; `*_long` 200 decode
  steps; `*_mixed` mixed prompt / decode steps at `--batch 2048`; `*_engprof` / `i1107old` the serving engine's 16 chats x (250 + 128)
  with `--engine-profile`; `*_ids.txt` the engine's greedy ids (`--engine-out`); `8b_{good,main,pre,post}_*` Qwen3-8B-NVFP4 16-row
  decode (`pre` / `post` = b980e3dec^1 / b980e3dec, the #1106 merge).
