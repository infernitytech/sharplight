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

With --queries "x,y x,y ..." (pixels of the first preprocessed view, pixel centres at integers) the tracking head runs too
(model(images, query_points=...)) and also writes:
  query_points.f32       the query points [N, 2]
  track_features.f32     the track head's feature maps after the tracker's fmap_norm [S, H/2, W/2, 128] (channels last)
  track.f32              the tracks of the last iteration [S, N, 2] in pixels of each preprocessed view
  vis.f32 / conf.f32     visibility and confidence after the sigmoid [S, N]

Usage: vggt-reference.py SRC MODEL_DIR OUT_DIR MODE [--queries "x,y x,y ..."] IMAGE...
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
    queries = None
    if paths and paths[0] == "--queries":
        queries = [[float(v) for v in q.split(",")] for q in paths[1].split()]
        paths = paths[2:]
    sys.path.insert(0, src)
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from safetensors.torch import load_file

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VGGT(enable_track=queries is not None)
    weights = os.path.join(model_dir, "model.safetensors")
    state = load_file(weights) if os.path.exists(weights) else torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if queries is not None or not m.startswith("track_head.")]
    if missing:
        raise SystemExit(f"missing weights: {missing[:5]}")
    model = model.to(device).eval()

    images = load_and_preprocess_images(paths, mode=mode).to(device)
    S, _, H, W = images.shape
    with torch.no_grad():
        normalized = (images - model.aggregator._resnet_mean[0]) / model.aggregator._resnet_std[0]
        patch_tokens = model.aggregator.patch_embed(normalized)["x_norm_patchtokens"]
        captured = {}
        if queries is not None:
            query_points = torch.tensor(queries, dtype=torch.float32, device=device)
            model.track_head.feature_extractor.register_forward_hook(lambda m, i, o: captured.__setitem__("fmaps", o))
            predictions = model(images, query_points=query_points)
        else:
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
    if queries is not None:
        fmaps = model.track_head.tracker.fmap_norm(captured["fmaps"][0].permute(0, 2, 3, 1))
        shapes["query_points"] = save("query_points", query_points)
        shapes["track_features"] = save("track_features", fmaps)
        shapes["track"] = save("track", predictions["track"][0])
        shapes["vis"] = save("vis", predictions["vis"][0])
        shapes["conf"] = save("conf", predictions["conf"][0])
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
    if queries is not None:
        info["queries"] = queries
        info["track"] = predictions["track"][0].cpu().tolist()
        info["vis"] = predictions["vis"][0].cpu().tolist()
    with open(os.path.join(out, "reference.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("views", "height", "width", "pose_enc", "depth_mean", "world_points_abs_mean")}, indent=1))


if __name__ == "__main__":
    main()
