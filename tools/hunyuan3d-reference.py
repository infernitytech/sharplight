#!/usr/bin/env python3
"""Reference outputs of Hunyuan3D 2.0 / 2mini / 2mv / 2.1 shape generation (the authors' code) for Sharplight's 3D tests.

Needs torch, torchvision, transformers 4.x, diffusers, einops, timm (2.1), opencv-python-headless, scikit-image, trimesh, pyyaml, safetensors, and a
checkout of the authors' repository (SRC): https://github.com/Tencent-Hunyuan/Hunyuan3D-2 for 2.0 / 2mini / 2mv, https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
for 2.1 (its hy3dshape package). Everything runs in f32 on the CPU unless HUNYUAN3D_CUDA=1 (then without TF32). The initial noise is drawn with numpy
(seed 0) and written, so the engine starts from the same latents; the field is sampled densely (VanillaVolumeDecoder).

MODEL_DIR is a hunyuan3d-dit-* folder (config.yaml + model.fp16.safetensors, or model.fp16.ckpt). IMAGE is an RGBA cut-out; for multi-view models (2mv)
a comma-separated list side=file with sides front, left, back, right. Writes into OUT_DIR (default MODEL_DIR/sharplight-reference):
  image.png        the RGBA input (multi-view: image-<side>.png per view, likewise framed / prepared)
  framed.png       ImageProcessorV2.recenter's result
  prepared.png     the 8-bit RGB image after the processor's resize (512 px)
  context.f32      DINOv2 tokens [1370, D] (multi-view: [views · 1370, D] with the view embeddings, in side order)
  noise.f32        initial latents [N, 64]
  latents.f32      latents after STEPS steps at guidance GUIDANCE (scheduler space, before 1 / scale_factor)
  trajectory.f32   the latents before each step and at the end [STEPS + 1, N, 64]
  velocity.f32     the first step's conditional velocity
  field64.f32      logits on the 65^3 grid over [-1.01, 1.01]^3 of the reference latents (x-major)
  mesh.ply         skimage's Lewiner marching cubes of the RES grid, vertices at the grid's true positions (index / RES; the authors divide by RES + 1)
  reference.json   settings and statistics

Usage: hunyuan3d-reference.py SRC MODEL_DIR IMAGE [OUT_DIR] [STEPS=10] [GUIDANCE=5] [RES=128]
"""
import json
import os
import sys
from unittest.mock import MagicMock

import numpy as np
import torch
from PIL import Image


def main() -> None:
    src, model_dir, image_path = sys.argv[1:4]
    out = sys.argv[4] if len(sys.argv) > 4 else os.path.join(model_dir, "sharplight-reference")
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    guidance = float(sys.argv[6]) if len(sys.argv) > 6 else 5.0
    res = int(sys.argv[7]) if len(sys.argv) > 7 else 128
    os.makedirs(out, exist_ok=True)
    sys.modules.setdefault("pymeshlab", MagicMock())   # the mesh postprocessors only
    if os.path.isdir(os.path.join(src, "hy3dshape")):
        sys.path.insert(0, os.path.join(src, "hy3dshape"))
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    else:
        sys.path.insert(0, src)
        from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    device = "cuda" if os.environ.get("HUNYUAN3D_CUDA") == "1" else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    checkpoint = os.path.join(model_dir, "model.fp16.safetensors")
    safetensors = os.path.exists(checkpoint)
    if not safetensors:
        checkpoint = os.path.join(model_dir, "model.fp16.ckpt")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(checkpoint, os.path.join(model_dir, "config.yaml"), device=device, dtype=torch.float32,
                                                            use_safetensors=safetensors)

    def save(name, tensor):
        tensor.detach().float().cpu().numpy().astype("<f4").tofile(os.path.join(out, name))

    def to_png(chw):
        return ((chw.permute(1, 2, 0).numpy() + 1) / 2 * 255).round().astype(np.uint8)

    if "=" in image_path:
        # Multi-view: the processor sorts the views by side (front, left, back, right).
        views = dict(part.split("=", 1) for part in image_path.split(","))
        image = {side: Image.open(path).convert("RGBA") for side, path in views.items()}
        for side, view in image.items():
            view.save(os.path.join(out, f"image-{side}.png"))
            framed, _ = pipe.image_processor.recenter(np.asarray(view), border_ratio=pipe.image_processor.border_ratio)
            Image.fromarray(framed).save(os.path.join(out, f"framed-{side}.png"))
        cond_inputs = pipe.prepare_image(image)
        tensor = cond_inputs.pop("image")
        order = sorted(image, key=lambda side: pipe.image_processor.view2idx[side])
        for side, chw in zip(order, tensor[0]):
            Image.fromarray(to_png(chw)).save(os.path.join(out, f"prepared-{side}.png"))
    else:
        image = Image.open(image_path).convert("RGBA")
        image.save(os.path.join(out, "image.png"))
        framed, _ = pipe.image_processor.recenter(np.asarray(image), border_ratio=pipe.image_processor.border_ratio)
        Image.fromarray(framed).save(os.path.join(out, "framed.png"))
        cond_inputs = pipe.prepare_image(image)
        tensor = cond_inputs.pop("image")
        Image.fromarray(to_png(tensor[0])).save(os.path.join(out, "prepared.png"))

    with torch.inference_mode():
        embedded = bool(getattr(pipe.model, "guidance_embed", False))
        cond = pipe.encode_cond(image=tensor, additional_cond_inputs=cond_inputs, do_classifier_free_guidance=not embedded, dual_guidance=False)
        save("context.f32", cond["main"][0])
        noise = torch.from_numpy(np.random.default_rng(0).standard_normal((1, *pipe.vae.latent_shape)).astype(np.float32)).to(device)
        save("noise.f32", noise[0])
        g = torch.tensor([guidance], device=device) if embedded else None

        def sample(start, record):
            pipe.scheduler.set_timesteps(sigmas=np.linspace(0, 1, steps), device=device)
            latents = start.clone()
            states, sigmas = [latents], []
            for i, t in enumerate(pipe.scheduler.timesteps):
                x = latents if embedded else torch.cat([latents] * 2)
                time = t.expand(x.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
                sigmas.append(float(time[0]))
                v = pipe.model(x, time, cond, guidance=g)
                if record and i == 0:
                    save("velocity.f32", v[0])
                if not embedded:
                    c, u = v.chunk(2)
                    v = u + guidance * (c - u)
                latents = pipe.scheduler.step(v, t, latents).prev_sample
                states.append(latents)
            return torch.cat(states), sigmas

        states, sigmas = sample(noise, True)
        latents = states[-1:]
        save("trajectory.f32", states)
        # How far the authors' own sampler drifts when the noise changes in the sixth digit: the scale to read free-running differences on.
        rel = lambda a, b: float(((a - b).pow(2).mean() / b.pow(2).mean()).sqrt())
        perturbed, _ = sample(noise * (1 + 1e-5 * torch.from_numpy(np.random.default_rng(1).standard_normal(noise.shape).astype(np.float32)).to(device)), False)
        drift = rel(perturbed[-1], states[-1])
        save("latents.f32", latents[0])
        decoded = pipe.vae(latents / pipe.vae.scale_factor)
        grid = lambda r: pipe.vae.volume_decoder(decoded, pipe.vae.geo_decoder, bounds=1.01, num_chunks=20000, octree_resolution=r, enable_pbar=False)[0].cpu().numpy()
        f64 = grid(64)
        f64.astype("<f4").tofile(os.path.join(out, "field64.f32"))
        fine = grid(res)

    from skimage.measure import marching_cubes
    import trimesh
    verts, faces, _, _ = marching_cubes(fine, 0.0, method="lewiner")
    verts = verts / res * 2.02 - 1.01
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=False)
    mesh.export(os.path.join(out, "mesh.ply"))
    meta = {
        "image": image_path if "=" in image_path else os.path.basename(image_path), "device": device, "steps": steps, "guidance": guidance, "resolution": res, "sigmas": sigmas,
        "guidance_embed": embedded, "perturbed_drift": drift, "latents_rms": float(latents.pow(2).mean().sqrt()), "field64_min": float(f64.min()), "field64_max": float(f64.max()),
        "field64_inside": int((f64 > 0).sum()), "vertices": int(len(verts)), "faces": int(len(faces)), "volume": float(mesh.volume),
        "bounds": [verts.min(0).tolist(), verts.max(0).tolist()],
    }
    with open(os.path.join(out, "reference.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
