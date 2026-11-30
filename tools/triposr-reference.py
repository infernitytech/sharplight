#!/usr/bin/env python3
"""Reference outputs of TripoSR (stabilityai/TripoSR, the authors' code from https://github.com/VAST-AI-Research/TripoSR) for the Sharplight 3D tests.

Needs torch, transformers, omegaconf, einops, trimesh, huggingface_hub (for the facebook/dino-vitb16 config), scikit-image and Pillow, plus a checkout of
the TripoSR repository (SRC). torchmcubes is not needed: the reference mesh comes from scikit-image's marching cubes on the same density grid.

The ViT position table is interpolated as transformers 4.35 (TripoSR's pinned version) does it: bicubic with scale_factor (grid + 0.1) / 14, which newer
transformers releases replaced by an exact size. The script patches that back in.

Steps: an RGBA IMAGE is prepared as run.py does (crop to the alpha bounding box, pad to a square, pad by the foreground ratio, composite on 50 % gray,
8-bit), an RGB one is taken as it is (run.py --no-remove-bg). Writes into OUT_DIR (default MODEL_DIR/sharplight-reference):
  prepared.png     the 8-bit RGB image the network sees before its own 512 px resize
  tokens.f32       DINO tokens [1025, 768]
  scene_codes.f32  triplanes [3, 40, 64, 64]
  density64.f32    density_act on the 64³ marching-cubes grid (x-major, as TSR.extract_mesh queries it)
  mesh.ply         the reference mesh at RES (default 256) with vertex colours (scikit-image marching cubes, threshold 25)
  reference.json   shapes, statistics and the settings

Usage: triposr-reference.py SRC MODEL_DIR IMAGE [OUT_DIR] [RES]
"""
import json
import math
import os
import sys
import types

import numpy as np
import torch
from PIL import Image


def patch_vit_interpolation() -> None:
    import transformers.models.vit.modeling_vit as vit

    def interpolate_pos_encoding(self, embeddings, height, width):
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embeddings.shape[1] - 1
        if num_patches == num_positions and height == width:
            return self.position_embeddings
        class_pos_embed = self.position_embeddings[:, 0]
        patch_pos_embed = self.position_embeddings[:, 1:]
        dim = embeddings.shape[-1]
        h0 = height // self.config.patch_size
        w0 = width // self.config.patch_size
        h0, w0 = h0 + 0.1, w0 + 0.1
        side = int(math.sqrt(num_positions))
        patch_pos_embed = patch_pos_embed.reshape(1, side, side, dim).permute(0, 3, 1, 2)
        patch_pos_embed = torch.nn.functional.interpolate(
            patch_pos_embed, scale_factor=(h0 / math.sqrt(num_positions), w0 / math.sqrt(num_positions)), mode="bicubic", align_corners=False)
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    vit.ViTEmbeddings.interpolate_pos_encoding = interpolate_pos_encoding


def prepare(path: str, ratio: float) -> Image.Image:
    image = Image.open(path)
    if image.mode != "RGBA":
        return image.convert("RGB")
    from tsr.utils import resize_foreground
    image = resize_foreground(image, ratio)
    pixels = np.array(image).astype(np.float32) / 255.0
    pixels = pixels[:, :, :3] * pixels[:, :, 3:4] + (1 - pixels[:, :, 3:4]) * 0.5
    return Image.fromarray((pixels * 255.0).astype(np.uint8))


def main() -> None:
    src, model_dir, image_path = sys.argv[1:4]
    out = sys.argv[4] if len(sys.argv) > 4 else os.path.join(model_dir, "sharplight-reference")
    res = int(sys.argv[5]) if len(sys.argv) > 5 else 256
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, src)
    sys.modules["torchmcubes"] = types.SimpleNamespace(marching_cubes=None)
    sys.modules.setdefault("rembg", types.ModuleType("rembg"))
    patch_vit_interpolation()
    from tsr.system import TSR
    from tsr.utils import scale_tensor

    device = "cuda" if torch.cuda.is_available() and os.environ.get("TRIPOSR_CPU") != "1" else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = TSR.from_pretrained(model_dir, config_name="config.yaml", weight_name="model.ckpt").to(device).eval()
    model.renderer.set_chunk_size(131072)

    prepared = prepare(image_path, 0.85)
    prepared.save(os.path.join(out, "prepared.png"))
    prepared = Image.open(os.path.join(out, "prepared.png")).convert("RGB")

    with torch.no_grad():
        rgb = model.image_processor(prepared, model.cfg.cond_image_size)[:, None].to(device)
        tokens = model.image_tokenizer(rgb.permute(0, 1, 4, 2, 3)).reshape(768, -1).T   # [1025, 768]
        scene_codes = model([prepared], device=device)            # [1, 3, 40, 64, 64]
    tokens.float().cpu().numpy().astype("<f4").tofile(os.path.join(out, "tokens.f32"))
    codes = scene_codes[0]
    codes.float().cpu().numpy().astype("<f4").tofile(os.path.join(out, "scene_codes.f32"))

    radius = model.renderer.cfg.radius

    def density_grid(r: int) -> torch.Tensor:
        model.set_marching_cubes_resolution(r)
        helper = model.isosurface_helper
        points = scale_tensor(helper.grid_vertices.to(device), helper.points_range, (-radius, radius))
        with torch.no_grad():
            return model.renderer.query_triplane(model.decoder, points, codes)["density_act"].view(r, r, r)

    d64 = density_grid(64)
    d64.float().cpu().numpy().astype("<f4").tofile(os.path.join(out, "density64.f32"))

    from skimage.measure import marching_cubes
    threshold = 25.0
    grid = density_grid(res).float().cpu().numpy()
    verts, faces, _, _ = marching_cubes(grid, threshold)
    verts = verts / (res - 1.0) * (2 * radius) - radius
    with torch.no_grad():
        colors = model.renderer.query_triplane(model.decoder, torch.from_numpy(verts.astype(np.float32)).to(device), codes)["color"].cpu().numpy()
    import trimesh
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=(np.clip(colors, 0, 1) * 255).astype(np.uint8), process=False)
    mesh.export(os.path.join(out, "mesh.ply"))

    meta = {
        "image": os.path.basename(image_path),
        "device": device,
        "radius": radius,
        "threshold": threshold,
        "resolution": res,
        "tokens_shape": list(tokens.shape),
        "scene_codes_shape": list(codes.shape),
        "scene_codes_rms": float(codes.pow(2).mean().sqrt()),
        "density64_max": float(d64.max()),
        "density64_inside": int((d64 > threshold).sum()),
        "vertices": int(len(verts)),
        "faces": int(len(faces)),
        "bounds": [verts.min(0).tolist(), verts.max(0).tolist()],
        "mean_color": colors.mean(0).tolist(),
    }
    with open(os.path.join(out, "reference.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
