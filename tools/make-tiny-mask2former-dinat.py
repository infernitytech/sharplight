#!/usr/bin/env python3
"""Writes a small random Mask2Former checkpoint on transformers' DiNAT backbone (#971).

No Mask2Former on DiNAT is published (only OneFormer's dinat_large checkpoints), so the Mask2Former + DiNAT path is checked on a random
model: transformers' `Mask2FormerForUniversalSegmentation` with `backbone_config` = `DinatConfig` (4 stage maps). transformers' DiNAT
needs NATTEN (`natten.functional.natten2dqkrpb` / `natten2dav`, e.g. natten 0.17.1 built from source for CPU with torch 2.4 and
transformers 4.46). The dilations exercise NATTEN's border windows for dilation > 1 and, in the last stage (12 x 12 at 384 px, kernel 5 x
dilation 3 = 15), the zero padding of grids smaller than kernel x dilation. The relative position biases are random (they start at zero).
Weights are scaled so the mask logits are spread (|logit| mostly > 0.1): masked attention thresholds them at 0, and near-zero logits
would make any f32 implementation flip mask pixels.

  python tools/make-tiny-mask2former-dinat.py ~/models/vision

writes `tiny-mask2former-dinat` there; then run `tools/vision-reference.py <dir> <384 px png>` (same venv).
"""

import os
import sys

import torch
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor, DinatConfig

VARIANTS = {
    "tiny-mask2former-dinat": dict(embed_dim=32, depths=[2, 2, 2, 2], num_heads=[2, 2, 4, 4], kernel_size=5, mlp_ratio=2.0,
                                   dilations=[[1, 8], [1, 4], [2, 1], [1, 3]]),
}

LABELS = ["person", "car", "tree", "sky", "road", "building", "dog"]


def main() -> None:
    out_root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/models/vision")
    for name, backbone in VARIANTS.items():
        torch.manual_seed(971)
        dinat = DinatConfig(out_features=["stage1", "stage2", "stage3", "stage4"], **backbone)
        config = Mask2FormerConfig(
            backbone_config=dinat,
            feature_size=64,
            mask_feature_size=64,
            hidden_dim=64,
            encoder_feedforward_dim=128,
            encoder_layers=2,
            decoder_layers=4,
            dim_feedforward=128,
            num_attention_heads=4,
            num_queries=12,
            num_labels=len(LABELS),
            id2label={i: label for i, label in enumerate(LABELS)},
            label2id={label: i for i, label in enumerate(LABELS)},
        )
        model = Mask2FormerForUniversalSegmentation(config).eval()
        with torch.no_grad():
            for pname, param in model.named_parameters():
                if pname.endswith(".rpb"):
                    param.uniform_(-1, 1)
                elif "norm" in pname and pname.endswith("weight"):
                    param.uniform_(0.5, 1.5)
            # Spread the class and mask logits (random init leaves them near zero).
            model.class_predictor.weight.mul_(20)
            for pname, param in model.model.transformer_module.decoder.mask_predictor.mask_embedder.named_parameters():
                if pname.endswith("weight"):
                    param.mul_(4)
        out = os.path.join(out_root, name)
        model.save_pretrained(out, safe_serialization=True)
        Mask2FormerImageProcessor(size={"height": 384, "width": 384}, size_divisor=32, num_labels=len(LABELS)).save_pretrained(out)
        print(out)


if __name__ == "__main__":
    main()
