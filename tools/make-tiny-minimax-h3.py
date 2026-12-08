#!/usr/bin/env python3
"""Creates tiny random MiniMax H3 transformers and diffusers reference outputs for the video-generation tests.

MiniMax H3 denoises video and stereo audio latents jointly in one packed sequence (text | conditioning rows | audio | video). Two
checkpoint forms exist: with a time embedder (MiniMaxAI's release, Comfy-Org's plain files) and "pruned" (Comfy-Org's pruned files and
the GGUF conversions, e.g. unsloth/MiniMax-H3-GGUF), whose AdaLN projections read the linear interpolation of a table of the
time-embedding curve (adaln_t_table) without an activation. This tool writes both as single files in the original tensor names
(the model's state-dict layout: fused qkv = [q; k; v], mlp.fc1 = [gate; value]) and the outputs of diffusers'
MiniMaxH3Transformer3DModel for three requests laid out by diffusers' own pipeline blocks:

  t2va     text only
  fl2va    first and last keyframe, vision rows inside the text
  ref2va   a reference picture, a reference video with its soundtrack and a reference audio clip

Written to OUT (default ~/models/video/tiny-random-minimax-h3):

  single/minimax_h3_fl2va.safetensors            time-embedder form
  single/minimax_h3_ref2va_pruned.safetensors    pruned form (random curve table)
  single/minimax_h3_ref2va_pruned-F16.gguf       the pruned form as GGUF without metadata, typed like the released files
                                                 (matrices F16 instead of a K-quant, norms and condition_proj BF16, AdaLN F16,
                                                 patch projections and heads F32)
  reference/*.f32                                raw little-endian f32 tensors described by reference/index.json

Reference tensors per case and form ("dense" / "pruned"): the graph inputs in the engine's conventions (latent [C, T, h, w],
condition_rows, audio_latent and audio_condition_rows as rows, context in the text encoder's order, timestep = sigma * 1000 of the
four timestep classes) and the outputs prediction [C, T, h, w] / audio_prediction as the negated model output (noise - data).
positions holds diffusers' position_ids in its packed order together with the row indices of every group.

The pruned reference is diffusers' model with the two differences of ComfyUI's comfy/ldm/minimax/model.py applied: the time embedding is
torch.lerp over adaln_t_table at t * (grid - 1), and the AdaLN projections take it without SiLU.

Requires torch, diffusers (with MiniMax H3), safetensors and gguf.
"""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

PATCH = (1, 2, 2)
CONFIG = dict(
    num_attention_heads=4,
    attention_head_dim=24,
    hidden_size=64,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=96,
    in_channels=4,
    audio_in_channels=6,
    text_dim=40,
    freq_dim=32,
    time_embed_hidden_dim=48,
    time_embed_dim=20,
    rope_freq_dim=3,
)
CURVE_DIM = 8
CURVE_GRID = 33
VIDEO_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2
CONDITION_LEVEL = 0.999

CASES = {
    "t2va": dict(text_tags=[1] * 7, frames=7, height=6, width=10, audio=37, anchors=(), references=[]),
    "fl2va": dict(text_tags=[1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1], frames=7, height=4, width=6, audio=37, anchors=("first", "last"), references=[]),
    "ref2va": dict(
        text_tags=[1, 0, 0, 1, 1, 0, 1, 1, 1],
        frames=2,
        height=4,
        width=8,
        audio=8,
        anchors=(),
        references=[
            dict(kind="image", frames=1, height=6, width=4, audio=0),
            dict(kind="video", frames=3, height=4, width=4, audio=11),
            dict(kind="audio", frames=0, height=0, width=0, audio=5),
        ],
    ),
}


class Reference:
    def __init__(self, folder):
        self.folder = folder
        self.index = {}
        os.makedirs(folder, exist_ok=True)

    def add(self, name, tensor):
        array = tensor.detach().to(torch.float32).cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor, np.float32)
        array.astype("<f4").tofile(os.path.join(self.folder, name + ".f32"))
        self.index[name] = list(array.shape)

    def save(self, extra):
        with open(os.path.join(self.folder, "index.json"), "w") as f:
            json.dump({"tensors": self.index, **extra}, f, indent=1)


def original_state(model):
    """diffusers names -> the original names (the inverse of diffusers' scripts/convert_minimax_h3_to_diffusers.py)."""
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = {}
    renames = [
        ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
        ("transformer_blocks.", "blocks."),
        ("time_embedder.linear_1.", "time_embedder.proj_in."),
        ("time_embedder.linear_2.", "time_embedder.proj_out."),
        ("audio_proj_in.", "audio_patch_proj."),
        ("audio_proj_out.", "final_layer.audio_out."),
        ("context_embedder.", "condition_proj."),
        ("norm_out.norm.", "final_layer.norm."),
        ("norm_out.linear.", "final_layer.adaln_proj.linear."),
        (".attn.norm_q.", ".attn.q_norm."),
        (".attn.norm_k.", ".attn.k_norm."),
        (".attn.to_out.0.", ".attn.out_proj."),
        (".ff.net.2.", ".mlp.fc2."),
    ]
    for key, value in state.items():
        if key.endswith(".attn.to_k.weight") or key.endswith(".attn.to_v.weight"):
            continue
        name = key
        for old, new in renames:
            name = name.replace(old, new)
        if name.startswith("proj_in."):
            name = "video_patch_proj." + name[len("proj_in."):]
        elif name.startswith("proj_out."):
            name = "final_layer.video_out." + name[len("proj_out."):]
        if name.endswith(".attn.to_q.weight"):
            prefix = key[: -len("to_q.weight")]
            value = torch.cat([state[prefix + "to_q.weight"], state[prefix + "to_k.weight"], state[prefix + "to_v.weight"]], dim=0)
            name = name[: -len("to_q.weight")] + "qkv_proj.weight"
        elif name.endswith(".ff.net.0.proj.weight"):
            # diffusers' SwiGLU reads [value; gate], the original [gate; value].
            hidden, gate = value.chunk(2, dim=0)
            value = torch.cat([gate, hidden], dim=0)
            name = name[: -len("ff.net.0.proj.weight")] + "mlp.fc1.weight"
        out[name] = value.contiguous()
    theta, freq = model.config.rope_theta, model.config.rope_freq_dim
    out["rope.inv_freq"] = 1.0 / (theta ** (torch.arange(0, 2 * freq, 2, dtype=torch.float32) / (2 * freq)))
    return out


def randomize(model, generator):
    """Random weights that keep every part visible in the output (norm scales away from 1, biases away from 0, small AdaLN outputs)."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or ".norm" in name and name.endswith(".weight") and parameter.ndim == 1 or "norm_q" in name or "norm_k" in name:
                parameter.copy_(1.0 + 0.3 * torch.randn(parameter.shape, generator=generator))
            elif "adaln_proj" in name or name.startswith("norm_out.linear"):
                parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
            elif parameter.ndim == 1:
                parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
            else:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) / parameter.shape[1] ** 0.5)


class CurveTime(torch.nn.Module):
    """The pruned form's time embedding: linear interpolation of the curve table at t * (grid - 1) (ComfyUI's _time_embedding)."""

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        self.linear_1 = torch.nn.Linear(1, 1)  # the model reads its weight's dtype

    def forward(self, t):
        t = t.to(torch.float32).reshape(-1)
        pos = t.clamp(0.0, 1.0) * (self.table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=self.table.shape[0] - 2)
        return torch.lerp(self.table[i0], self.table[i0 + 1], (pos - i0).unsqueeze(1))


def make_pruned(generator):
    """A model whose AdaLN projections read CURVE_DIM curve coordinates without SiLU, and its curve table."""
    from diffusers import MiniMaxH3Transformer3DModel

    model = MiniMaxH3Transformer3DModel(**{**CONFIG, "time_embed_dim": CURVE_DIM}).eval()
    randomize(model, generator)
    table = torch.cumsum(0.2 * torch.randn(CURVE_GRID, CURVE_DIM, generator=generator), dim=0)
    model.time_proj = torch.nn.Identity()
    model.time_embedder = CurveTime(table)
    hidden = CONFIG["hidden_size"]
    for block in model.transformer_blocks:
        linear = block.adaln_proj.linear
        block.adaln_proj.forward = lambda temb, linear=linear: linear(temb).view(-1, 6 * hidden).chunk(6, dim=-1)
    norm_out = model.norm_out

    def final(hidden_states, temb, timestep_indices):
        shift, scale = norm_out.linear(temb).chunk(2, dim=-1)
        return norm_out.norm(hidden_states) * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)

    norm_out.forward = final
    return model, table


def pruned_state(model, table):
    state = original_state(model)
    state = {k: v for k, v in state.items() if not k.startswith("time_embedder.")}
    state["adaln_t_table"] = table.clone()
    return state


def write_gguf(path, state):
    import gguf

    writer = gguf.GGUFWriter(path, arch="")
    writer.kv_data[0].clear()  # the released files carry no metadata at all
    for name, tensor in state.items():
        array = tensor.to(torch.float32).numpy()
        if name.endswith("norm.weight") or name.startswith("condition_proj."):
            raw = tensor.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            writer.add_tensor(name, raw, raw_shape=array.shape, raw_dtype=gguf.GGMLQuantizationType.BF16)
        elif "adaln_proj" in name or (array.ndim == 2 and not name.startswith(("video_patch_proj", "audio_patch_proj", "final_layer.video_out", "final_layer.audio_out", "adaln_t_table"))):
            writer.add_tensor(name, array.astype(np.float16))
        else:
            writer.add_tensor(name, array.astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def unpatchify(rows, channels, frames, height, width):
    """The inverse of diffusers' patchify_video_latents for a 1x2x2 patch: rows [T*h/2*w/2, C*4] -> [C, T, h, w]."""
    x = rows.reshape(frames, height // 2, width // 2, channels, 1, 2, 2)
    return x.permute(3, 0, 4, 1, 5, 2, 6).reshape(channels, frames, height, width)


def layout(case):
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as bd

    tags = torch.tensor(case["text_tags"])
    channels = CONFIG["in_channels"]
    audio_channels = CONFIG["audio_in_channels"]
    generator = torch.Generator().manual_seed(len(case["text_tags"]) * 1000 + case["frames"])
    condition_latents, audio_condition_rows = [], []
    if case["references"]:
        references = []
        for reference in case["references"]:
            references.append(SimpleNamespace(kind=reference["kind"], has_audio=reference["audio"] > 0))
            if reference["kind"] != "audio":
                condition_latents.append(torch.randn(1, channels, reference["frames"], reference["height"], reference["width"], generator=generator))
            if reference["audio"] > 0:
                audio_condition_rows.append(torch.randn(reference["audio"] * 2, audio_channels, generator=generator))
        packed = bd.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            tags, references, condition_latents, audio_condition_rows, case["frames"], case["height"], case["width"], case["audio"],
            PATCH, 2, AUDIO_TAG, VIDEO_TAG)
    else:
        for _ in case["anchors"]:
            condition_latents.append(torch.randn(1, channels, 1, case["height"], case["width"], generator=generator))
        packed = bd.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            tags, case["frames"], case["height"], case["width"], case["audio"], PATCH, 2, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=case["anchors"])
    position_ids, token_tags, video_indices, audio_indices, text_indices, condition_video, condition_audio = packed
    target = torch.randn(1, channels, case["frames"], case["height"], case["width"], generator=generator)
    audio = torch.randn(case["audio"] * 2, audio_channels, generator=generator)
    context = torch.randn(len(case["text_tags"]), CONFIG["text_dim"], generator=generator)
    condition_rows = [bd.patchify_video_latents(latents, PATCH) for latents in condition_latents]
    target_rows = bd.patchify_video_latents(target, PATCH)
    assert torch.equal(unpatchify(target_rows, channels, case["frames"], case["height"], case["width"]), target[0])
    assert sum(rows.shape[0] for rows in condition_rows) == condition_video
    assert sum(rows.shape[0] for rows in audio_condition_rows) == condition_audio
    return SimpleNamespace(
        position_ids=position_ids, token_tags=token_tags, video_indices=video_indices, audio_indices=audio_indices, text_indices=text_indices,
        condition_video=condition_video, condition_audio=condition_audio, target=target[0], audio=audio, context=context,
        condition_rows=torch.cat(condition_rows) if condition_rows else None,
        audio_condition_rows=torch.cat(audio_condition_rows) if audio_condition_rows else None,
        video_rows=torch.cat(condition_rows + [target_rows]), audio_rows=torch.cat(audio_condition_rows + [audio]))


def run(model, case, packed, video_sigma, audio_sigma):
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as bd

    video_t, audio_t = 1.0 - video_sigma, 1.0 - audio_sigma
    timesteps, timestep_indices = bd.MiniMaxH3SetTimestepsStep.build_row_timesteps(
        packed.video_indices, packed.audio_indices, packed.condition_video, packed.condition_audio, packed.text_indices.numel(),
        video_t, audio_t, max(video_t, CONDITION_LEVEL), 1.0)
    with torch.no_grad():
        video, audio = model(
            hidden_states=packed.video_rows[None], audio_hidden_states=packed.audio_rows[None], encoder_hidden_states=packed.context[None],
            timestep=timesteps, timestep_indices=timestep_indices, token_tags=packed.token_tags, position_ids=packed.position_ids,
            video_indices=packed.video_indices, audio_indices=packed.audio_indices, text_indices=packed.text_indices, return_dict=False)
    channels = CONFIG["in_channels"]
    prediction = unpatchify(video[0, packed.condition_video:], channels, case["frames"], case["height"], case["width"])
    return -prediction, -audio[0, packed.condition_audio:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/video/tiny-random-minimax-h3"))
    args = parser.parse_args()

    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(2289)
    dense = MiniMaxH3Transformer3DModel(**CONFIG).eval()
    randomize(dense, generator)
    pruned, table = make_pruned(generator)

    single = os.path.join(args.out, "single")
    os.makedirs(single, exist_ok=True)
    save_file(original_state(dense), os.path.join(single, "minimax_h3_fl2va.safetensors"))
    pruned_weights = pruned_state(pruned, table)
    save_file(pruned_weights, os.path.join(single, "minimax_h3_ref2va_pruned.safetensors"))
    write_gguf(os.path.join(single, "minimax_h3_ref2va_pruned-F16.gguf"), pruned_weights)

    schedules = {}
    for points in (5, 9, 30):
        for shift in (12.0, 3.0):
            scheduler = MiniMaxH3Scheduler(shift=shift)
            scheduler.set_timesteps(points)
            schedules[f"{points}@{shift:g}"] = [float(s) for s in scheduler.sigmas]

    reference = Reference(os.path.join(args.out, "reference"))
    video_sigma = schedules["5@12"][2]
    audio_sigma = schedules["5@3"][2]
    cases = {}
    for name, case in CASES.items():
        packed = layout(case)
        reference.add(f"{name}_latent", packed.target)
        reference.add(f"{name}_audio_latent", packed.audio)
        reference.add(f"{name}_context", packed.context)
        reference.add(f"{name}_positions", packed.position_ids)
        if packed.condition_rows is not None:
            reference.add(f"{name}_condition_rows", packed.condition_rows)
        if packed.audio_condition_rows is not None:
            reference.add(f"{name}_audio_condition_rows", packed.audio_condition_rows)
        for form, model in (("dense", dense), ("pruned", pruned)):
            prediction, audio_prediction = run(model, case, packed, video_sigma, audio_sigma)
            reference.add(f"{name}_{form}_prediction", prediction)
            reference.add(f"{name}_{form}_audio_prediction", audio_prediction)
        cases[name] = {
            **case,
            "text_indices": packed.text_indices.tolist(),
            "video_indices": packed.video_indices.tolist(),
            "audio_indices": packed.audio_indices.tolist(),
            "condition_video_rows": packed.condition_video,
            "condition_audio_rows": packed.condition_audio,
        }

    reference.save({
        "config": {**CONFIG, "curve_dim": CURVE_DIM, "curve_grid": CURVE_GRID},
        "cases": cases,
        "schedules": schedules,
        "timestep": [video_sigma * 1000, audio_sigma * 1000, min(video_sigma, 1.0 - CONDITION_LEVEL) * 1000, 0.0],
    })
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
