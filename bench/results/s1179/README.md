Raw output of docs/benchmarks.md section 357 (#1179): #1109's FP8 decode GEMMs at 9-16 rows re-measured on the RTX PRO 6000
Blackwell Max-Q (fedora-blackwell, 188 SMs), CUDA. "after" = main 4d3486a2d (Release BatchBench / CLI), "before" = c4958e3df^1
(main just before the #1109 merge).

prof/     ROWS=16 ONLY=sl bench/results/s1021/profile.sh for qwen3-8b-fp8 and qwen38-27b-fp8 (decode16 + prompt2048); compare with
          bench/results/s1021/prof/ (§333's build, same scripts) and the vLLM profiles there
steps/    BatchBench --sizes 9,12,16,24,32 (unprofiled), before / after alternated, two runs each per model
harness/  bench/s84_fp8dec sweep at 16 rows (-DUNCAPPED, RF 2 / 4 x KS 2-16, RT 1; "back to back" is the number to read; KS 16 on
          K 5120 / 17408 does not divide the K blocks and is not a valid configuration), bw_100mb.txt = bw.cu read ceiling
serve/    bench/s234_gate.sh serve, 16 streams, 3 rounds, engine order sharplight → vllm; serve_b/ the second pass vllm → sharplight
queue_*.log  the gate's queue output
