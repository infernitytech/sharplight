"""
Marlin-format checkpoints (GPTQ checkpoint_format "marlin", AutoAWQ version "marlin"): the library's own dequantization, taken from
vLLM's Marlin GEMM kernel (CUDA) applied to an identity matrix (every product has one non-zero term, so the f16 output is exactly the weight
the kernel dequantizes). Run in the vllm environment with a GPU:

    CUDA_VISIBLE_DEVICES=0 python hf_quant_reference_marlin.py <checkpoint dir> [...]

Act-order checkpoints (X.g_idx + X.g_idx_sort_indices) go through the kernel's act-order path (the input gathered by g_idx_sort_indices,
groups by the sorted g_idx, is_k_full), which vLLM 0.34 dropped: run those with vllm==0.11.0 (apply_gptq_marlin_linear with g_idx).

Writes <checkpoint dir>/sharplight-reference/marlin_weights.safetensors (F16 [N, K] per module, named <module>, in the checkpoint's input
column order), which hf_quant_reference_formats3.py reads in place of its own dequantizer for these checkpoints.
"""
import inspect
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear, marlin_make_workspace_new
    from vllm.scalar_type import scalar_types
    takes_g_idx = "g_idx" in inspect.signature(apply_gptq_marlin_linear).parameters
    for directory in sys.argv[1:]:
        quant = json.load(open(os.path.join(directory, "config.json")))["quantization_config"]
        bits = quant["bits"]
        wtype = scalar_types.uint4b8 if bits == 4 else scalar_types.uint8b128
        weights = {}
        with safe_open(os.path.join(directory, "model.safetensors"), "pt") as f:
            names = set(f.keys())
            for key in sorted(k for k in names if k.endswith(".qweight")):
                stem = key[:-len(".qweight")]
                qweight, scales = f.get_tensor(key).cuda(), f.get_tensor(stem + ".scales").cuda()
                k, n = qweight.shape[0] * 16, scales.shape[1]
                workspace = marlin_make_workspace_new(qweight.device)
                eye = torch.eye(k, dtype=torch.float16, device="cuda")
                empty = torch.empty(0, dtype=torch.int, device="cuda")
                if stem + ".g_idx_sort_indices" in names:
                    if not takes_g_idx:
                        raise SystemExit(f"{directory}: act-order Marlin needs a vLLM with act-order support (vllm==0.11.0)")
                    sort_indices = f.get_tensor(stem + ".g_idx_sort_indices").cuda().to(torch.int)
                    g_idx = f.get_tensor(stem + ".g_idx").cuda().to(torch.int)[sort_indices]   # vLLM keeps g_idx sorted
                    out = apply_gptq_marlin_linear(eye, qweight, scales, empty, g_idx, sort_indices, workspace, wtype, n, k, True,
                                                   use_fp32_reduce=True)
                elif takes_g_idx:
                    out = apply_gptq_marlin_linear(eye, qweight, scales, empty, empty, empty, workspace, wtype, n, k, True, use_fp32_reduce=True)
                else:
                    out = apply_gptq_marlin_linear(eye, qweight, scales, empty, workspace, wtype, n, k, use_fp32_reduce=True)
                weights[stem] = out.T.contiguous().cpu()
        os.makedirs(os.path.join(directory, "sharplight-reference"), exist_ok=True)
        save_file(weights, os.path.join(directory, "sharplight-reference", "marlin_weights.safetensors"))
        print(directory, len(weights), "weights")


if __name__ == "__main__":
    main()
