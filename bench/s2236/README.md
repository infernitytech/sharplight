# #2236 Metal matrix: Sharplight vs mlx-lm vs llama.cpp on the Mac mini M6

Gemma 4 E4B and Qwen3-1.7B / 4B / 8B at 4 and 8 bits on the 16 GB Mac mini, each engine on files it shares with Sharplight:

- **MLX rows**: mlx-community's affine group quantizations (group 64, 4 or 8 bits), run by mlx-lm and by Sharplight from the same
  safetensors. Sharplight reads 4-bit bit-exactly (as `q4_1_g64` since #2278, `q4_1` before) and 8-bit too (as `q8_1_g64` since #2279, decoded to BF16 before; docs/model-support.md, "MLX quantization").
- **GGUF rows**: Q4_K_M / Q8_0, run by llama.cpp Metal and by Sharplight from the same file.

Report: docs/benchmarks/2236.md. The #1292 matrix (bench/s1292) covers llama.cpp and vllm-metal for Gemma 4 E4B on every backend.

| file | what |
| --- | --- |
| `models.tsv` | the checkpoints, in run order (the columns of bench/s1292/models.tsv) |
| `run.sh` | per checkpoint: download, two passes of every engine back to back, the quality gate, delete; writes `bench/results/s2236/<host>/` |
| `mlx_bench.py` | the mlx-lm side of the protocol (through `generate_step`) and its wikitext perplexity (`--ppl`) |
| `mem_guard.py` | wraps every engine run: memory pressure, swap-outs and wired peak into `mem.tsv`; kills a run past `WIRED_LIMIT_MB` |
| `report.py` | the faster pass per cell, bar charts (bench/s1292/simple_report.py's), numbers, tally, quality and memory tables; `--gaps` lists the cells below 0.95x |
| `mlx_chunks.py` | gap analysis: mlx-lm's prefill time per chunk by depth (the depth-independent part and the attention slope) |
| `sharplight_profile.sh` | gap analysis: Sharplight's per-kernel Metal profile at `--bench N`, summed per launch class (attention, FFN, other GEMMs, logits, norms) |
| `notes.md` | the hand-written sections of the report (gap analysis, other findings), appended by `report.py --notes` |
| `render.sh` | re-renders docs/benchmarks/2236.md and its charts from `bench/results/s2236/Mac-mini` |
| `test_report.py` | tests of the report's pass merge and gap rule (`python3 bench/s2236/test_report.py`) |

## Protocol

bench/s1251_matrix.sh's (docs/benchmarks.md §364) at this issue's points:

- **ppN** (512 / 4K / 16K): prefill of N random tokens from an empty cache, 2,048 rows per pass.
- **tgN** (0 / 4K / 16K): 64 decode steps at depth N. Depth 0 is a 1-token prompt for Sharplight (`--bench 1`) and mlx-lm, `-d 0` for llama-bench.
- All layers on the GPU, f16 KV cache, one sequence, greedy, 3 timed runs per point (mean; llama-bench's statistic).
- mlx-lm runs through `mlx_lm.generate.generate_step`, the loop behind `mlx_lm.generate` and its server: ppN is the time to the first
  token, tgN the 64 tokens after it.
- Every engine of a checkpoint runs back to back, twice (`pass1/`, `pass2/`); the report takes the faster pass per cell for every
  engine alike.
- Quality gate: wikitext-2 perplexity as `llama-perplexity -c 2048 --chunks 4` computes it (bench/PplBench, `mlx_bench.py --ppl`,
  llama-perplexity) on the file each engine was timed on, plus a greedy chat answer of Sharplight.
- Sharplight on Metal runs as in bench/s1292/run.sh: `SHARPLIGHT_MTL_PREFAULT_LOCK=0 SHARPLIGHT_MTL_NO_COPY=0` (#1294, #1307).

## Running

```bash
# Mac mini: llama.cpp Metal build in ~/src/llama.cpp-b12774/build/bin, mlx-lm in the ~/.venvs/vllm-metal venv, wikitext-2-raw in
# ~/models/s2236/wikitext (https://huggingface.co/datasets/ggml-org/ci, wikitext-2-raw-v1.zip)
bench/s2236/run.sh                               # everything (~3 h, ~75 GB of downloads, one checkpoint on disk at a time)
MODELS=qwen17b ROWS="mlx-4bit q4_k_m" bench/s2236/run.sh
python3 bench/s2236/report.py --gaps             # cells below 0.95x of the best engine
bench/s2236/render.sh                            # docs/benchmarks/2236.md + docs/benchmarks/2236/*.svg
PASSES=0 MODELS=e4b bench/s2236/run.sh           # the quality gate only
```

Results: `bench/results/s2236/<host>/pass<k>/` (raw engine output, `status.tsv`, `mem.tsv`), `quality.tsv`, `ppl_*.log`, `chat_*.txt`,
`passes.tsv` (written by the report), `gap/` (the profiles and chunk timings behind the gap analysis).

`run.sh` takes the machine-wide GPU lock per engine run (tools/gpu_lock.py), so test runs of other slots interleave between engines,
not inside a measurement. Sharplight is not loaded on an 8-bit MLX file whose BF16 decode (twice the file) passes `SL_BF16_LIMIT_GB`
(10): the row is recorded as `n/a` (#2279). PplBench falls back to 1,024-row steps where 2,048 logits rows overflow (Gemma's vocabulary, #2282).
mlx-lm's perplexity puts BOS first where the tokenizer adds it or the chat template writes it (Gemma).
