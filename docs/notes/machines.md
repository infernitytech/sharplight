# Machine notes

Agent notes moved from CLAUDE.md (#1065). Per-machine toolchain and asset notes: SDK paths, `$LLAMA_ROOT` reference builds, HF tokens, provisioned model sets, the RTX PRO 4500 container. Short versions are in CLAUDE.md "Machines".
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Many suites need model assets under `~/models` (tiny-* test models, audio, whisper.cpp, sd, onnx) and skip without
  them; the layout table is in docs/handoff/README.md, tiny models are regenerable with `tools/make-tiny-*.py` /
  `tools/mk_tiny_*.py` / `tools/model-assets`. fedora-ws is provisioned (2026-11-26, issue #15): tiny hf/gguf models
  (including the tokenizer-source dirs the generators copy from — they skip the copy silently when the source dir is
  missing, leaving models without `tokenizer.json`), audio, whisper.cpp, sd (incl. full sd15-diffusers weights) and
  the onnx survey set, plus the small real checkpoints some suites load directly (distil-small.en,
  Qwen3-Embedding-0.6B, ERNIE-4.5-0.3B-PT, Llama-3.2-1B-Instruct); only the optional ~800 GB real-checkpoint parity
  models are absent (their tests skip). The stored HF token on fedora-ws is expired — set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
  when downloading public models there; `glslc` is at `~/.local/bin/glslc`. `$LLAMA_ROOT` (llama.cpp reference builds
  for the bench/ scripts) is `LLAMA_ROOT=~/.local/share/llama.cpp` with the b11177 `cuda12` and `vulkan` release builds (`LLAMA_CUDA_BUILD=cuda12`;
  the feed models are in `~/models/gguf/feed/`, #4 / benchmarks §137); a llama.cpp checkout at the pinned parity commit 8ca5a80 sits unbuilt in
  `~/scratch/llama.cpp`. A CPU build of b12774 (Gemma 4 conversion; no CUDA toolkit on fedora-ws) for the feed quality check is the git worktree
  `~/scratch/llama.cpp-b12774` of `~/scratch/llama.cpp-up` (#1374); transformers 5.25 with CUDA torch is `~/venvs/diffusers-cuda`.
  vLLM on fedora-ws (#1025, docs/benchmarks/1025.md): `~/.venvs/vllm` (vLLM 0.34.0, torch 2.14.0+cu132), the §234 checkpoints plus
  Qwen3-30B-A3B-GPTQ-Int4 in `~/models/hfsnap/`. FlashInfer's JIT (gpt-oss) needs nvcc: the pip CUDA 13.2 toolkit in `~/.venvs/cuda132`
  (`JIT_CUDA=~/.venvs/cuda132/lib/python3.12/site-packages/nvidia/cu13 PATH=~/.venvs/cuda132/bin:$PATH` for ninja). The host load average
  is usually 5-10 from other slots: run `bench/s234_gate.sh` with `MAX_LOAD=16`. HF downloads: `hf download` stalls here; parallel ranged
  curl of `resolve/main/<file>` with stall restarts reaches the ~11 MB/s line limit. On fedora-blackwell the b11177 release builds sit in `~/llama-ref/{cuda12,vulkan}/llama-b11177` (CUDA 12.8 build
  with its cudart libraries copied in; the CUDA 13.4 build needs a newer driver than 610.57; #97); run with `LD_LIBRARY_PATH` set to that folder.
  b12948 (reads the current NVFP4 GGUF layout) is in `~/llama-ref/b12948/runtime.llama-b12948-{cuda12,vulkan}` (`LLAMA_DIR=~/llama-ref/b12948`,
  #1293). Its source checkout (`convert_hf_to_gguf.py`, Gemma 4 / Qwen3.5-family converters) is `~/src/llama.cpp-b12948`; for
  `quality-check.py --llama` link its top-level entries and `build/bin -> ~/llama-ref/b12948/runtime.llama-b12948-cuda12` into one folder
  (#1375). Single-stream downloads from huggingface.co run at ~1-2 MB/s here, 16 range requests at ~100 MB/s: fetch big checkpoints with
  `aria2c -x16 -s16` (#1430). The #1292 checkpoints are in `~/models/s1292`. #1393: `huggingface_hub.snapshot_download` with `hf_xet` and 16 workers reached 84-130 MB/s; the BF16 `Qwen/Qwen4-35B-A3B` is in `~/models/hf/Qwen4-35B-A3B`, llama.cpp b13023 (CUDA 12.8 release build with its cudart copied in; reads `qwen4exp`) in `~/llama-ref/b13023/runtime.llama-b13023-cuda12/llama-b13023`, transformers main (5.27.0.dev0, `qwen4_moe`) with CUDA torch in `~/.venvs/hfmain`. `~/.local/cuda-13.2`'s nvcc rejects the host gcc 16, so llama.cpp CUDA builds from source need `-allow-unsupported-compiler` or a release build. fedora-blackwell has no `/usr/local/cuda`: vLLM's FlashInfer JIT uses the venv's
  `nvidia/cu13` nvcc (13.5 against 13.0 runtime headers; `bench/s1251_matrix.sh` sets CUDA_HOME, the CCCL check flag and a libcudart link).
  The GPU also drives the desktop: measure in two passes and keep the faster one per engine (`bench/s1292/best_pass.py`).
  Disk (#1400, 2026-12-06, 1042 → 1083 GB free of 3.7 TB): `/home` is btrfs (zstd, async discard), so `df` catches up with deletions only
  after `sync` and ~30 s. Most of the disk is the owner's own data (Steam, Documents, Downloads, other projects' workspaces and `~/.cache`
  folders), so leave it alone. The project uses `~/models` (~1.1 TB), the HF hub cache (~120 GB: image / 3D models that docs reference, no
  copies of `~/models`), `~/.cache/uv` (`uv cache prune` is safe) and `~/scratch`. The sweep deleted `~/scratch` entries of done issues
  (~38 GB), `gguf/ZAYA1-8B-prezaya`, NuGet's http-cache and the bin/obj of idle slots. `~/scratch` keeps what main references
  (`llama.cpp-up`, `llama.cpp-b12774`, `nightly`, `tok`, `i80`, `i245`, `i471`, `i559`, `minicpmv-stage`) plus `gliner` (#1166 / #1168).
  `~/models/gguf/inkling2-mini-i557` holds this machine's copy of the Inkling-2-Mini IQ4_NL / DSpark GGUFs from docs/notes/llm-families.md.

- 68a2a82ba96a (RTX PRO 4500 container): `dotnet` is `~/.dotnet/dotnet` (not on PATH), the NVIDIA Vulkan ICD does not
  initialize, so GPU work runs on CUDA (`SHARPLIGHT_TEST_PROVIDER=cuda`, `bench/ParitySweep ... --cuda`, `SpecBench --provider cuda`; Vulkan suites skip).
  `LLAMA_ROOT=~/llama` holds the b11177 CUDA 12.8 release build with its cudart in `runtime.llama-b11177-cuda12` (#178; use
  `LLAMA_CUDA_BUILD=cuda12`; the CUDA 13.4 build needs a newer driver); Gemma 4 31B Q4_K_M is in `~/models/gguf/gemma-4-31B/`. ONNX GPU baselines (#70): `~/venvs/ort` has onnxruntime-gpu 1.32 + TensorRT 10.16 (`tensorrt-cu13-libs<11`); `source bench/onnx/env.sh` with `TRT_LIB=~/venvs/ort/lib/python3.12/site-packages/tensorrt_libs` for `ort-trt` (`bench/results/s213/trt.sh`). For the #24 sweep an upstream llama.cpp HEAD CUDA build was made with `cmake -B build -DGGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` (`tools/parity/llama_reference.py` takes a
  `LLAMA_ROOT` folder holding `runtime.llama-<commit>-cuda13` → `build/bin`).

- 9031898e6dc8 (RTX 5090 container, #1251): `dotnet` is `~/.dotnet/dotnet` (prepend it to PATH, set `DOTNET_ROOT`). NVIDIA Vulkan does not
  initialize (the loader finds `libGLX_nvidia.so.0` but gets no `vkCreateInstance`), so Vulkan work goes to fedora-blackwell / fedora-ws.
  `LLAMA_ROOT=~/.local/share/llama.cpp` holds the b12948 `runtime.llama-b12948-cuda12` (release build plus its cudart; the CUDA 13.5 build
  needs a newer driver than 595) and `-vulkan` builds. Qwen3.8-27B GGUFs (lmstudio Q4_K_M / Q8_0, unsloth UD-Q4_K_M) are in `~/models/gguf/Qwen3.8-27B/`,
  `unsloth/Qwen3.8-27B-NVFP4`, `cyankiwi/Qwen3.8-27B-AWQ-INT4` and `google/gemma-4-E4B-it-qat-w4a16-ct` (#1330) in `~/models/hfsnap/`, Qwen3.5-0.8B (bf16) and its block-128 FP8 copy `Qwen3.5-0.8B-FP8` in `~/models/hf/` (#1248), wikitext-2 in `~/data/wikitext2_test.txt`. Context-matrix harness: `bench/s1251_matrix.sh`
  (docs/benchmarks.md section 364).
