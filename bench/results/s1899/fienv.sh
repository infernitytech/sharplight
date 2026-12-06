# source fienv.sh: FlashInfer's JIT env for the vLLM venv on fedora-blackwell (as bench/s1251_matrix.sh: CUDA_HOME from the venv's
# nvidia/cu13 wheel, CCCL's toolkit check off, a -L folder with libcudart.so, few jobs).
VLLM_VENV=${VLLM_VENV:-$HOME/.venvs/vllm}
for d in "$VLLM_VENV"/lib/python3*/site-packages/nvidia/cu1[0-9]; do
  if [ -x "$d/bin/nvcc" ]; then
    export CUDA_HOME=$d; LINKS=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/s1251-cudart; mkdir -p "$LINKS"
    ln -sf "$(ls "$d"/lib/libcudart.so.* | head -1)" "$LINKS/libcudart.so"
    export FLASHINFER_EXTRA_CUDAFLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK FLASHINFER_EXTRA_LDFLAGS=-L$LINKS MAX_JOBS=4
    export PATH=$VLLM_VENV/bin:$CUDA_HOME/bin:$PATH
  fi
done
