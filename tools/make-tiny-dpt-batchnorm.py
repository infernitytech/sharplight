#!/usr/bin/env python3
"""A tiny random DPT depth estimator with batch norm in the fusion units (use_batch_norm_in_fusion_residual), for the Sharplight vision tests (#724).

No released depth checkpoint uses that option, so the folding of the batch norms into the fusion convolutions is checked on this one. Running statistics
and affine parameters are randomized (fresh ones would make the norms near identities).

Usage: make-tiny-dpt-batchnorm.py OUT_DIR, then tools/vision-reference.py OUT_DIR IMAGE.
Python environment: torch (CPU), transformers (a venv, never the system Python).
"""
import sys

import torch
from transformers import DPTConfig, DPTForDepthEstimation, DPTImageProcessor


def main() -> None:
    out = sys.argv[1]
    torch.manual_seed(724)
    config = DPTConfig(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64, image_size=64, patch_size=16,
        backbone_out_indices=[0, 1, 2, 3], neck_hidden_sizes=[16, 32, 64, 64], fusion_hidden_size=32, reassemble_factors=[4, 2, 1, 0.5],
        readout_type="project", use_batch_norm_in_fusion_residual=True, architectures=["DPTForDepthEstimation"],
    )
    model = DPTForDepthEstimation(config).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
                module.weight.uniform_(0.5, 1.5)
                module.bias.uniform_(-0.2, 0.2)
    model.save_pretrained(out, safe_serialization=True)
    DPTImageProcessor(size={"height": 64, "width": 64}, keep_aspect_ratio=False, image_mean=[0.5] * 3, image_std=[0.5] * 3).save_pretrained(out)


if __name__ == "__main__":
    main()
