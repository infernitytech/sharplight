#!/usr/bin/env python3
"""Writes small random Mask2Former checkpoints on transformers' ResNet backbone (#790).

facebook released no Mask2Former checkpoint with a ResNet backbone on the Hub (only Swin), so the ResNet path is checked on random
models: transformers' `Mask2FormerForUniversalSegmentation` with `backbone_config` = `ResNetConfig` (loaded through `load_backbone`,
4 stage maps). The batch norms get random statistics and affine parameters so that folding them into the convolutions is tested.
Weights are scaled so the mask logits are spread (|logit| mostly > 0.1): masked attention thresholds them at 0, and near-zero logits
would make any f32 implementation flip mask pixels.

  python tools/make-tiny-mask2former-resnet.py ~/models/vision

writes `tiny-mask2former-resnet-bottleneck` (ResNet-50-shaped bottleneck stages, `downsample_in_bottleneck`) and
`tiny-mask2former-resnet-basic` (ResNet-18-shaped basic blocks) there; then run `tools/vision-reference.py <dir> <384 px png>` on each.
"""

import os
import sys

import torch
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor, ResNetConfig

VARIANTS = {
    "tiny-mask2former-resnet-bottleneck": dict(layer_type="bottleneck", embedding_size=32, hidden_sizes=[64, 128, 192, 256], depths=[2, 1, 2, 1],
                                               downsample_in_bottleneck=True),
    "tiny-mask2former-resnet-basic": dict(layer_type="basic", embedding_size=32, hidden_sizes=[32, 48, 64, 96], depths=[2, 2, 2, 2]),
}

LABELS = ["person", "car", "tree", "sky", "road", "building", "dog"]


def main() -> None:
    out_root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/models/vision")
    for name, backbone in VARIANTS.items():
        torch.manual_seed(790)
        resnet = ResNetConfig(out_features=["stage1", "stage2", "stage3", "stage4"], **backbone)
        config = Mask2FormerConfig(
            backbone_config=resnet,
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
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.running_mean.uniform_(-0.5, 0.5)
                    module.running_var.uniform_(0.5, 2.0)
                    module.weight.uniform_(0.5, 1.5)
                    module.bias.uniform_(-0.2, 0.2)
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
