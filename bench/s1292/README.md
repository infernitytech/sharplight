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
| `table.py` | merges host folders into Markdown, HTML (`--html`) and long-form CSV (`--csv`) tables |

## Checkpoints (searched on huggingface.co, 2026-12-03)

| model | family | row | checkpoint | engines |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B | 4-bit | `q4_k_m` | lmstudio-community/Qwen3.8-27B-GGUF Q4_K_M | Sharplight, llama.cpp |
| | | `w4a16` | cyankiwi/Qwen3.8-27B-AWQ-INT4 (compressed-tensors, group 32) | vLLM CUDA, Sharplight |
| | 8-bit | `q8_0` | lmstudio-community/Qwen3.8-27B-GGUF Q8_0 | Sharplight, llama.cpp |
| | | `fp8` | Qwen/Qwen3.8-27B-FP8 (official) | vLLM CUDA, Sharplight |
| | NVFP4 | `nvfp4` | unsloth/Qwen3.8-27B-NVFP4 (as in §364; nvidia/Qwen3.8-27B-NVFP4 (ModelOpt) also exists) | vLLM CUDA, Sharplight |
| | | `nvfp4-gguf` | cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF | llama.cpp, Sharplight |
| Gemma 4 E4B-it | 4-bit | `q4_k_m` | unsloth/gemma-4-E4B-it-GGUF Q4_K_M | Sharplight, llama.cpp |
| | | `w4a16` | google/gemma-4-E4B-it-qat-w4a16-ct (official QAT) | vLLM CUDA, Sharplight |
| | | `mlx-4bit` | lmstudio-community/gemma-4-E4B-it-MLX-4bit | vllm-metal |
| | 8-bit | `q8_0` | unsloth/gemma-4-E4B-it-GGUF Q8_0 | Sharplight, llama.cpp |
| | | `fp8` | axteam/gemma-4-E4B-it-FP8-dynamic (no official FP8 exists) | vLLM CUDA, Sharplight |
| | | `mlx-8bit` | lmstudio-community/gemma-4-E4B-it-MLX-8bit | vllm-metal |
| | NVFP4 | `nvfp4` | unsloth/gemma-4-E4B-it-NVFP4 (compressed-tensors) | vLLM CUDA, Sharplight |
| | | `nvfp4-gguf` | FreedomAISVR/Gemma-4-E4B-it-NVFP4-GGUF | llama.cpp, Sharplight |
| | | `mlx-nvfp4` | mlx-community/gemma-4-e4b-it-nvfp4 | vllm-metal |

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
python3 bench/s1292/table.py bench/results/s1292 --md matrix.md --html matrix.html --csv matrix.csv
```

Useful variables:

- `DRY_RUN=1` prints the plan.
- `MODELS`, `ROWS` and `ENGINES` select a subset.
- `CTXS` / `CTXS_<model>` set the context sizes.
- `DELETE_AFTER=1` deletes each checkpoint after its runs.

A re-run replaces that engine's files and its `status.tsv` line.

Engines that produce no number keep their status (`fail` / `partial` with the first error line, `n/a`). The table shows them
as such, so a gap is visible rather than missing.

Results without a matching quality check don't count as a comparison (§364: PPL against llama-perplexity). This matters most
for the new formats here: `w4a16`, `nvfp4-gguf` and the FP8 Gemma.
