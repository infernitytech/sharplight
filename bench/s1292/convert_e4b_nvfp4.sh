#!/bin/bash
# Gemma 4 E4B NVFP4 GGUF for llama.cpp b12948 (#1293): the published NVFP4 GGUFs of E4B (FreedomAISVR, WhiskyAKM) predate
# llama.cpp's per-tensor NVFP4 scales and fail to load in b12948 ("tensor ... of type nvfp4 requires a weight scale, but
# '....scale' is missing; re-convert the model"). So this converts unsloth/gemma-4-E4B-it-NVFP4 (the manifest's `nvfp4` hf row,
# i.e. the same weights vLLM and Sharplight run) with b12948's own convert_hf_to_gguf.py.
#
# That checkpoint is mixed compressed-tensors: NVFP4 MLPs (31 of 42 layers), FP8 per-channel attention and 11 FP8 MLPs, and
# int8 per-channel per-layer embeddings. b12948's converter handles the first two but not the int8 group, hence a two-hunk
# patch (llama-b12948-convert-ct-channel-int.patch): dequantize channel-wise int pack-quantized tensors, and don't rename their
# weight_packed to the NVFP4 name. --outtype q8_0 stores the non-NVFP4 tensors as Q8_0 (they are 8-bit in the checkpoint).
#
# usage: LLAMA_SRC=<llama.cpp git checkout> bench/s1292/convert_e4b_nvfp4.sh [models dir (~/models/s1292)]
#   PYTHON: an interpreter with torch, numpy, safetensors and sentencepiece (default ~/.venvs/vllm/bin/python)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS_DIR=${1:-$HOME/models/s1292}
PY=${PYTHON:-$HOME/.venvs/vllm/bin/python}
SRC=$MODELS_DIR/gemma-4-E4B-it-NVFP4
OUT=$MODELS_DIR/gemma-4-E4B-it-NVFP4-GGUF-b12948/gemma-4-E4B-it-NVFP4.gguf
WT=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1292/llama-b12948
[ -f "$SRC/model.safetensors" ] || python3 -I "$HERE/fetch.py" unsloth/gemma-4-E4B-it-NVFP4 - "$SRC" > /dev/null
if [ ! -d "$WT" ]; then
  git -C "${LLAMA_SRC:?set LLAMA_SRC to a llama.cpp git checkout with tag b12948}" worktree add -f "$WT" b12948
  git -C "$WT" apply "$HERE/llama-b12948-convert-ct-channel-int.patch"
fi
mkdir -p "$(dirname "$OUT")"
(cd "$WT" && PYTHONPATH=gguf-py "$PY" convert_hf_to_gguf.py "$SRC" --outtype q8_0 --outfile "$OUT")
echo "$OUT"
