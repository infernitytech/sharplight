# #1292 benchmark matrix: Qwen3.8-27B and Gemma 4 E4B on every backend

Sharplight against llama.cpp and vLLM for two models at three quantization families. Each benchmark runs at several context
sizes (512 / 4K / 16K / 32K tokens by default). The protocol is #1251's (`bench/s1251_matrix.sh`, docs/benchmarks.md §364):

- **ppN**: prefill of N random tokens from an empty cache, at 2,048 rows per pass.
- **tgN**: 64 decode steps at depth N.
- Same for every engine: all layers on the GPU, flash attention, f16 KV for GGUFs, one sequence, no speculation, no prefix cache.

| file | what |
| --- | --- |
| `models.tsv` | the checkpoints: one line per file, its family (q4 / 8bit / nvfp4) and the engines that load it |
| `fetch.py` | downloads one manifest line from huggingface.co (standard library only, skips mmproj files) |
| `run.sh` | runs this host's backends over the manifest and writes `bench/results/s1292/<host>/` with `status.tsv` |
| `table.py` | merges host folders into Markdown, HTML (`--html`) and long-form CSV (`--csv`) tables; `--summary` adds Sharplight / best reference per model, family and backend on top, `--note` caveat lines under it (#1295) |
| `quality.sh` | the quality gate: PplBench vs llama-perplexity (wikitext-2) per backend and a greedy chat answer per Sharplight row (#1293) |
| `simple_report.py` | the user-friendly report (#1388, charts #1392, bar charts #1444): one figure per model x bit width x phase with a horizontal bar chart per context size, one bar per engine x backend (grouped by backend with its GPU; an engine's bar is its fastest file of the bit width, no file formats shown); fastest value of a backend in bold; each Sharplight bar keeps its commit and the targeted changes it predates (`TARGETED_CHANGES`); numbers in a collapsed table; `--model e4b,qwen27b`; test `test_simple_report.py`; current report: docs/benchmarks/1444.md (same-file line charts: 1392.md) |
| `max_ctx.py` | a checkpoint's trained context for the `CTXS` entry `max` (#2825); test `test_max_ctx.py` |
| `best_pass.py` | merges two or more passes of one host: per engine and checkpoint the pass with the higher geometric mean (#1293) |
| `vllm_compat.py` | a vLLM 0.33-loadable view (`qwen4_exp` names, tokenizer-compat, symlinked weights) of a Qwen4-35B-A3B checkpoint whose config says `qwen4_moe` (#2351) |
| `convert_e4b_nvfp4.sh` | makes the Gemma 4 E4B NVFP4 GGUF for llama.cpp b12948 from unsloth's checkpoint (+ `llama-b12948-convert-ct-channel-int.patch`) |

## Checkpoints (searched on huggingface.co, 2026-12-03)

| model | family | row | checkpoint | engines |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B | 4-bit | `q4_k_m` | lmstudio-community/Qwen3.8-27B-GGUF Q4_K_M | Sharplight, llama.cpp |
| | | `w4a16` | cyankiwi/Qwen3.8-27B-AWQ-INT4 (compressed-tensors, group 32) | vLLM CUDA, Sharplight |
| | 8-bit | `q8_0` | lmstudio-community/Qwen3.8-27B-GGUF Q8_0 | Sharplight, llama.cpp |
| | | `fp8` | Qwen/Qwen3.8-27B-FP8 (official) | vLLM CUDA, Sharplight |
| | NVFP4 | `nvfp4` | unsloth/Qwen3.8-27B-NVFP4 (as in §364; nvidia/Qwen3.8-27B-NVFP4 (ModelOpt) also exists) | vLLM CUDA, Sharplight |
| | | `nvfp4-gguf` | williamliao/Qwen3.8-27B-NVFP4-GGUF Qwen3.8-27B-Nvidia-NVFP4.gguf (#1293: cdiamond's MTP file has the old NVFP4 layout, see below) | llama.cpp, Sharplight |
| Gemma 4 E4B-it | 4-bit | `q4_k_m` | unsloth/gemma-4-E4B-it-GGUF Q4_K_M | Sharplight, llama.cpp |
| | | `w4a16` | google/gemma-4-E4B-it-qat-w4a16-ct (official QAT) | vLLM CUDA, Sharplight |
| | | `mlx-4bit` | lmstudio-community/gemma-4-E4B-it-MLX-4bit | vllm-metal |
| | 8-bit | `q8_0` | unsloth/gemma-4-E4B-it-GGUF Q8_0 | Sharplight, llama.cpp |
| | | `fp8` | axteam/gemma-4-E4B-it-FP8-dynamic (no official FP8 exists) | vLLM CUDA, Sharplight |
| | | `mlx-8bit` | lmstudio-community/gemma-4-E4B-it-MLX-8bit | vllm-metal |
| | NVFP4 | `nvfp4` | unsloth/gemma-4-E4B-it-NVFP4 (compressed-tensors) | vLLM CUDA, Sharplight |
| | | `nvfp4-gguf` | local: unsloth/gemma-4-E4B-it-NVFP4 converted by `convert_e4b_nvfp4.sh` (#1293; artifact `models/s1292/gemma-4-E4B-it-NVFP4-b12948.gguf`) | llama.cpp, Sharplight |
| | | `mlx-nvfp4` | mlx-community/gemma-4-e4b-it-nvfp4 | vllm-metal |
| Qwen4-35B-A3B (MoE, #2330; `MODELS=qwen4`, not in the default set) | 4-bit | `q4_k_m` | lmstudio-community/Qwen4-35B-A3B-GGUF Q4_K_M (36.1 GB, one file) | Sharplight, llama.cpp |
| | | `w4a16` | Brian6145/Qwen4-35B-A3B-AWQ-INT4 (compressed-tensors pack-quantized, int4 group 32 with zero points; no official 4-bit exists) | vLLM CUDA, Sharplight |
| | 8-bit | `q8_0` | lmstudio-community/Qwen4-35B-A3B-GGUF Q8_0 (split in 2 files, 60 GB; `fetch.py` downloads every shard) | Sharplight, llama.cpp |
| | | `fp8` | Qwen/Qwen4-35B-A3B-FP8 (official, block-128 FP8, 60.2 GB) | vLLM CUDA, Sharplight |
| | NVFP4 | `nvfp4` | RadixArk/Qwen4-35B-A3B-NVFP4 (compressed-tensors NVFP4 on the experts, 46.9 GB) | vLLM CUDA, Sharplight |

Qwen4-35B-A3B (#2330): the BF16 release (114 GB) does not fit the 96 GB GPU, so it has no row. Its only NVFP4 GGUF
(noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF) keeps the per-layer-embedding table in a second file (`ple-*.gguf`) that is not a
GGUF split, so the NVFP4 family has no GGUF row. The safetensors repos hold Qwen's remote-code tiktoken
tokenizer and a `tokenizer-compat/` folder with a standard `tokenizer.json` (`fetch.py` keeps it); the vLLM driver feeds token ids, so
should vLLM refuse to load the remote-code tokenizer, run that cell directly:
`bench/s1251_matrix.sh vllm qwen4-<row> <dir> --tokenizer <dir>/tokenizer-compat` (`run.sh` passes no extra arguments). The 16 GB Mac mini does not run it.
vLLM 0.33 registers the model only under its pre-release name `qwen4_exp` (the AWQ checkpoint still carries it and loads as is);
the official FP8 and RadixArk's NVFP4 configs say `qwen4_moe`, which its config parser rejects (#2351). `vllm_compat.py <dir>` makes
`<dir>-vllmcompat` (renamed config, the tokenizer-compat files, weights symlinked); run those vLLM cells on it:
`OUT_DIR=bench/results/s1292/<host> bench/s1251_matrix.sh vllm qwen4-fp8 ~/models/s1292/Qwen4-35B-A3B-FP8-vllmcompat`.

NVFP4 GGUFs (#1293): llama.cpp b12948 reads NVFP4 only with per-tensor weight scales (`<tensor>.scale`). The earlier published files
(cdiamond's Qwen MTP GGUF, FreedomAISVR's and WhiskyAKM's E4B GGUFs) lack them and fail with "requires a weight scale ... re-convert the
model". No current-layout E4B NVFP4 GGUF existed on 2026-12-03, so `convert_e4b_nvfp4.sh` converts unsloth's checkpoint, the same weights
as the `nvfp4` row. A manifest repo `local/<dir>` means a file made on the host: `fetch.py` only checks that it is there.

Why several files per family:

- llama.cpp reads only GGUF, and vLLM (CUDA) reads no GGUF of these architectures. So every family has a GGUF row and a
  safetensors row.
- Sharplight runs both, so each of its numbers has a same-file reference: llama.cpp for the GGUFs, vLLM for the safetensors.
- llama.cpp has no FP8 type, so its 8-bit cells are Q8_0.

**vLLM has no Vulkan backend** (its install docs cover CUDA, ROCm, XPU, CPU and Apple Silicon only), so the vLLM Vulkan
cells are recorded as `n/a`.

On Metal, vLLM is the [vllm-metal](https://docs.vllm.ai/projects/vllm-metal) plugin. It runs MLX files, so the table compares
Sharplight's GGUF of the same bit width against it (`table.py` `MLX_PAIRS`). Qwen3.8-27B is not run on the 16 GB Mac mini; #1279
covers it.

## Running

```bash
dotnet build samples/Sharplight.Cli -c Release      # run.sh builds it when missing
# CUDA + Vulkan host (fedora-blackwell): vLLM from ~/.venvs/vllm, llama.cpp release builds as runtime.llama-<build>-{cuda12,vulkan}
SHARPLIGHT_VK_DEVICES=<gpu> LLAMA_DIR=<dir> LLAMA_BUILD=<build> VLLM_VENV=~/.venvs/vllm bench/s1292/run.sh cuda vulkan
# Mac mini (Gemma 4 E4B only): llama.cpp Metal build, vllm-metal venv
MODELS=e4b LLAMA_DIR=~/src/llama.cpp-b12774/build/bin VLLM_METAL_VENV=<venv> DELETE_AFTER=1 bench/s1292/run.sh metal
# tables over every host folder
python3 bench/s1292/table.py bench/results/s1292 --summary --md matrix.md --html matrix.html --csv matrix.csv
# user-friendly report (bar charts per context size)
python3 bench/s1292/simple_report.py --model e4b,qwen27b --md docs/benchmarks/<issue>.md --svg-dir docs/benchmarks/<issue> --html report.html
```

The merged report of both hosts is the artifact `reports/s1292-benchmark-matrix` (docs/benchmarks.md §392.8, #1295).
The bar-chart report (docs/benchmarks/1444.md) is the artifact `reports/s1444-benchmark-charts`: stand-alone `report.html` with the charts inline, `report.md`, `1444/*.svg` (the #1392 line charts: `reports/s1392-benchmark-charts`, #1398); upload a re-rendered report the same way (`mgent artifact put <dir> reports/s<issue>-benchmark-charts`). The line charts of 1392.md come from the #1392 version of `simple_report.py`; `bench/results/s1451/fedora-blackwell/render.sh` re-renders 1392.md and 1444.md in place after a matrix run (#1451).

Useful variables:

- `DRY_RUN=1` prints the plan.
- `MODELS`, `ROWS` and `ENGINES` select a subset.
- `CTXS` / `CTXS_<model>` set the context sizes.
- `max` in `CTXS` (#2825) is each checkpoint's largest prompt: its trained context (`max_ctx.py`: config.json
  `max_position_embeddings`, `text_config` first; GGUF `<arch>.context_length`; no YaRN extension) minus the 128 tokens every
  engine's context gets on top of the prompt for decoding. Gemma 4 E4B: 130,944 (labelled `128K-128`), Qwen3.8-27B: 262,016.
  Against vLLM at the maximum: `CTXS="32768 max" ENGINES="sharplight-cuda vllm" MODELS="e4b qwen27b qwen4" bench/s1292/run.sh cuda`
  (test: `python3 bench/s1292/test_max_ctx.py`).
- `DELETE_AFTER=1` deletes each checkpoint after its runs.
- An engine left out of `ENGINES` keeps its earlier status line (#1293).

A re-run replaces that engine's files and its `status.tsv` line.

Engines that produce no number keep their status (`fail` / `partial` with the first error line, `n/a`). The table shows them
as such, so a gap is visible rather than missing.

Quality gate and passes (#1293):

```bash
SHARPLIGHT_VK_DEVICES=0 LLAMA_DIR=<dir> bench/s1292/quality.sh cuda vulkan      # quality.tsv, ppl_*.log, chat_*.txt
OUT_DIR=<scratch>/pass2/<host> ... bench/s1292/run.sh cuda vulkan             # a second pass on a shared desktop GPU
python3 bench/s1292/best_pass.py bench/results/s1292/<host> <scratch>/pass1/<host> <scratch>/pass2/<host>
```

`best_pass.py` merges into the host folder: rows the passes didn't measure keep their `status.tsv` / `checkpoints.tsv` /
`passes.tsv` lines, so a re-run of one row (`ROWS=... ENGINES=...`) can be merged into the full folder (#1379). Passes are labelled
`<pass>` for the `<pass>/<host>` layout, or by their own folder name. Test: `python3 bench/s1292/test_best_pass.py`.

PplBench runs with `--bos auto`: llama-perplexity starts each window with BOS where the vocabulary adds one, and without it Gemma's PPL
is ~4x higher. On a host without `/usr/local/cuda`, the vLLM runs take nvcc from the venv's `nvidia/cu13` wheel (see `s1251_matrix.sh`).
Without nvcc, FlashInfer's JIT modules fail to build, and vLLM fails on the NVFP4 checkpoints or picks other kernels.

Results without a matching quality check don't count as a comparison (§364: PPL against llama-perplexity). This matters most
for the new formats here: `w4a16`, `nvfp4-gguf` and the FP8 Gemma.
