#!/usr/bin/env python3
"""Reference outputs of VGGT (facebook/VGGT-1B, the authors' code from https://github.com/facebookresearch/vggt) for the Sharplight 3D tests.

Needs torch, torchvision, numpy, Pillow, huggingface_hub, safetensors and a checkout of the vggt repository (SRC, put on sys.path). The model runs
in float32 (no autocast, TF32 off) on the GPU if there is one, else on the CPU.

The images are loaded with vggt.utils.load_fn.load_and_preprocess_images (MODE crop: width 518, height to a multiple of 14, centre crop to 518;
pad: the longer side 518, white padding to a 518 square). Writes into OUT_DIR:
  images.f32             the preprocessed images [S, 3, H, W] in [0, 1] (what the network sees before its own normalization)
  patch_tokens.f32       DINOv2 patch tokens after its final norm [S, (H/14)·(W/14), 1024]
  pose_enc.f32           camera pose encodings of the last iteration [S, 9] (translation, quaternion xyzw, fov_h, fov_w)
  extrinsic.f32          camera-from-world [S, 3, 4] (OpenCV axes) and intrinsic.f32 [S, 3, 3] from pose_encoding_to_extri_intri
  depth.f32 / depth_conf.f32               [S, H, W]
  world_points.f32 / world_points_conf.f32 [S, H, W, 3] / [S, H, W]
  reference.json         shapes, settings and the image file names

Usage: vggt-reference.py SRC MODEL_DIR OUT_DIR MODE IMAGE...
"""
import json
import os
import sys

import numpy as np
import torch


def main() -> None:
    if len(sys.argv) < 6:
        print(__doc__)
        sys.exit(2)
    src, model_dir, out, mode = sys.argv[1:5]
    paths = sys.argv[5:]
    sys.path.insert(0, src)
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from safetensors.torch import load_file

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VGGT(enable_track=False)
    weights = os.path.join(model_dir, "model.safetensors")
    state = load_file(weights) if os.path.exists(weights) else torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not m.startswith("track_head.")]
    if missing:
        raise SystemExit(f"missing weights: {missing[:5]}")
    model = model.to(device).eval()

    images = load_and_preprocess_images(paths, mode=mode).to(device)
    S, _, H, W = images.shape
    with torch.no_grad():
        normalized = (images - model.aggregator._resnet_mean[0]) / model.aggregator._resnet_std[0]
        patch_tokens = model.aggregator.patch_embed(normalized)["x_norm_patchtokens"]
        predictions = model(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], (H, W))

    os.makedirs(out, exist_ok=True)

    def save(name: str, tensor: torch.Tensor) -> list:
        array = tensor.detach().float().cpu().numpy().astype(np.float32)
        array.tofile(os.path.join(out, name + ".f32"))
        return list(array.shape)

    shapes = {
        "images": save("images", images),
        "patch_tokens": save("patch_tokens", patch_tokens),
        "pose_enc": save("pose_enc", predictions["pose_enc"][0]),
        "extrinsic": save("extrinsic", extrinsic[0]),
        "intrinsic": save("intrinsic", intrinsic[0]),
        "depth": save("depth", predictions["depth"][0, ..., 0]),
        "depth_conf": save("depth_conf", predictions["depth_conf"][0]),
        "world_points": save("world_points", predictions["world_points"][0]),
        "world_points_conf": save("world_points_conf", predictions["world_points_conf"][0]),
    }
    info = {
        "mode": mode,
        "images": [os.path.basename(p) for p in paths],
        "views": S,
        "height": H,
        "width": W,
        "device": device,
        "torch": torch.__version__,
        "shapes": shapes,
        "pose_enc": predictions["pose_enc"][0].cpu().tolist(),
        "depth_mean": float(predictions["depth"].mean()),
        "world_points_abs_mean": float(predictions["world_points"].abs().mean()),
    }
    with open(os.path.join(out, "reference.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("views", "height", "width", "pose_enc", "depth_mean", "world_points_abs_mean")}, indent=1))


if __name__ == "__main__":
    main()
