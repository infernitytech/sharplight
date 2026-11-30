"""
AutoAWQ ExLlama-version checkpoints (quantization_config.version "exllama"): the library's own dequantization, taken from the ExLlama
kernel applied to an identity matrix (every product has one non-zero term, so the f16 output is exactly the weight the kernel dequantizes).
AutoAWQ's own ExLlama extension (autoawq-kernels' exl_ext) has no build for current GPUs; vLLM's GPTQ GEMM with use_exllama is the same
ExLlama kernel (q4_matrix shuffle + q4 matmul, GPTQ layout with zero points stored minus one), so the weights take AutoAWQ's
WQLinear_Exllama.post_init path (unpack_reorder_pack, AutoAWQ 0.2.9, loaded through awq_standalone) and then vLLM's gptq_shuffle +
gptq_gemm(use_exllama=True). Checkpoints already in the repacked layout (qweight [K / 8, N]) skip unpack_reorder_pack. Run in the vllm
environment (vllm==0.11.0, with `uv pip install autoawq==0.2.9 --no-deps`) with a GPU:

    CUDA_VISIBLE_DEVICES=0 python hf_quant_reference_exllama.py <checkpoint dir> [...]

Writes <checkpoint dir>/sharplight-reference/exllama_weights.safetensors (F16 [N, K] per module, named <module>), which
hf_quant_reference_formats3.py reads in place of its own dequantizer for these checkpoints.
"""
import inspect
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from awq_standalone import packing_utils  # noqa: E402


def main():
    from vllm import _custom_ops as ops
    gemm_takes_g_idx = "b_g_idx" in inspect.signature(ops.gptq_gemm).parameters
    for directory in sys.argv[1:]:
        quant = json.load(open(os.path.join(directory, "config.json")))["quantization_config"]
        assert quant["quant_method"] == "awq" and quant["version"] == "exllama", directory
        weights = {}
        with safe_open(os.path.join(directory, "model.safetensors"), "pt") as f:
            for key in sorted(k for k in f.keys() if k.endswith(".qweight")):
                stem = key[:-len(".qweight")]
                qweight, qzeros, scales = f.get_tensor(key), f.get_tensor(stem + ".qzeros"), f.get_tensor(stem + ".scales")
                n = scales.shape[1]
                if qweight.shape[1] != n:                       # GEMM layout as stored: WQLinear_Exllama.post_init's repack
                    qweight, qzeros = packing_utils().unpack_reorder_pack(qweight.cuda(), qzeros.cuda(), 4)
                qweight, qzeros, scales = qweight.cuda().contiguous(), qzeros.cuda().contiguous(), scales.cuda().contiguous()
                k = qweight.shape[0] * 8
                empty = torch.empty(0, dtype=torch.int, device="cuda")
                eye = torch.eye(k, dtype=torch.float16, device="cuda")
                if gemm_takes_g_idx:
                    ops.gptq_shuffle(qweight, empty, 4)
                    out = ops.gptq_gemm(eye, qweight, qzeros, scales, empty, True, 4)
                else:
                    ops.gptq_shuffle(qweight, 4)
                    out = ops.gptq_gemm(eye, qweight, qzeros, scales, True, False, 4)
                weights[stem] = out.T.contiguous().cpu()
        os.makedirs(os.path.join(directory, "sharplight-reference"), exist_ok=True)
        save_file(weights, os.path.join(directory, "sharplight-reference", "exllama_weights.safetensors"))
        print(directory, len(weights), "weights")


if __name__ == "__main__":
    main()
