#!/usr/bin/env python3
"""Reference runs of MiniMax H3 on the released weights (#2341): diffusers' pieces on the unsloth GGUF transformer and text encoder.

The engine's MiniMax H3 pipeline (#2289, #2336-#2339) was verified on tiny random models only. This tool runs the same requests as
tools/make-tiny-minimax-h3-pipeline.py, step by step in the order of diffusers 0.43's modular pipeline, on the released files of
ROOT (ComfyUI's layout, the engine's input):

  diffusion_models/minimax_h3_{fl2va,ref2va}_pruned-<Q>.gguf   the transformer (unsloth/MiniMax-H3-GGUF)
  text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf             the cut Qwen3-VL-32B (unsloth/MiniMax-H3-GGUF)
  diffusers/{vae,audio_vae,text_encoder,transformer}/          MiniMaxAI/MiniMax-H3's diffusers VAEs (weights) and configurations

The GGUF tensors are dequantized (gguf-py) and loaded into transformers' Qwen3VLForConditionalGeneration (cut to 50 layers, the
hidden state after layer 50 taken by a hook) and into diffusers' MiniMaxH3Transformer3DModel through diffusers' own single-file
converter (convert_minimax_h3_transformer_checkpoint_to_diffusers, qkv_layout "stacked" or --qkv-layout interleaved) with the pruned
form's two changes of ComfyUI's comfy/ldm/minimax/model.py (time embedding = lerp over adaln_t_table at t * (grid - 1), AdaLN
projections without SiLU; see tools/make-tiny-minimax-h3.py). Weights are held at f16 / bf16 on the GPU and every decoder layer /
transformer block runs at f32 (its weights upcast while it runs), so the reference is the dequantized weights computed in f32. TF32 is
off for matrix products and cuDNN (main): PyTorch's default cuDNN TF32 in the vision tower's patch embedding alone moves the ref2va context by
0.24 (relative RMS) through one massive-activation row (#2557; tools/minimax-h3-text-encoder-states.py has the per-layer states).

Cases (all 22 frames, 8 sigma points = 7 transformer evaluations): t2va (prompt only, 640x384), fl2va (first + last keyframe, the
canvas size given, so neither keyframe is resized), ref2va (a 2048x2048 reference picture, so the 2048 short-edge rule is the identity,
and a 0.6 s stereo clip). Media are written as the engine reads them; noise as in the tiny tool (<case>_noise, <case>_audio_noise,
<case>_posterior_<i>, <case>_condition_<i>). Results per case: <case>_context [L, 5120] (text-encoder rows in the prompt's order),
<case>_latent [24, 7, h, w], <case>_audio_latent [2N, 32], <case>_frames [22, 3, H, W] in [0, 1], <case>_audio [S, 2], and
<case>_step0_prediction / <case>_step0_audio_prediction (the first evaluation's output as noise - data) for the one-step check.

With --layout-check the tool instead measures, for both qkv layouts, how well one denoiser evaluation recovers a clean latent (the
video VAE's encoding of the fl2va keyframes' clip) from a noised copy: a wrong layout predicts noise.

Requires ~/venvs/diffusers (torch, diffusers 0.43, transformers 5, gguf, safetensors) and a GPU with ~70 GB free.
"""

import argparse
import gc
import importlib.util
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = (1, 2, 2)
VIDEO_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2
CONDITION_LEVEL = 0.999
ENCODE_SEED = 42
POINTS = 8
FPS = 24
TE_LAYERS = 50
REFERENCE_EDGE = 2048
DEVICE = "cuda"

CASES = {
    "t2va": dict(variant="fl2va", prompt="A red fox trots through fresh snow in a quiet pine forest, its paws crunching softly.",
                 height=384, width=640, frames=22, keyframes=[], references=[]),
    "fl2va": dict(variant="fl2va", prompt="The camera slowly pushes in towards the portal of the gothic cathedral at sunset, birds sing.",
                  height=448, width=640, frames=22, keyframes=["cathedral", "cathedral-zoom"], references=[]),
    "ref2va": dict(variant="ref2va", prompt="The man in the beige coat from <Picture 1> walks along the sunny street while <Audio 1> plays.",
                   height=512, width=512, frames=22, keyframes=[], references=[dict(kind="image", picture="street"), dict(kind="audio", seconds=0.6)]),
}

PICTURES = {
    "cathedral": "~/models/flux/cathedral.png",
    "street": "~/models/vision/oneformer-coco-swin-large/sharplight-sample.png",
}


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def free():
    gc.collect()
    torch.cuda.empty_cache()


def gguf_tensors(path):
    """(name, f32 tensor in torch's shape, ggml type name) of every tensor of a GGUF file, dequantized."""
    from gguf import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(path)
    for tensor in reader.tensors:
        shape = tuple(int(x) for x in reversed(tensor.shape.tolist()))
        values = dequantize(tensor.data, tensor.tensor_type)
        yield tensor.name, torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).reshape(shape), tensor.tensor_type.name


class F32WhileRunning:
    """Holds a module's parameters at their storage dtype and upcasts them to f32 while the module runs."""

    def __init__(self, modules):
        self.dtypes = {}
        for module in modules:
            module.register_forward_pre_hook(self.up)
            module.register_forward_hook(self.down)

    def up(self, module, args):
        for parameter in module.parameters():
            self.dtypes[parameter] = parameter.data.dtype
            parameter.data = parameter.data.float()

    def down(self, module, args, output):
        for parameter in module.parameters():
            parameter.data = parameter.data.to(self.dtypes.pop(parameter))


class OffloadedF32:
    """Holds a module's parameters in host memory and copies them to the GPU at f32 while the module runs (--offload)."""

    def __init__(self, modules):
        self.host = {}
        for module in modules:
            for parameter in module.parameters():
                self.host[parameter] = parameter.data
            module.register_forward_pre_hook(self.up)
            module.register_forward_hook(self.down)

    def up(self, module, args):
        for parameter in module.parameters():
            parameter.data = self.host[parameter].to(DEVICE, torch.float32, non_blocking=True)

    def down(self, module, args, output):
        for parameter in module.parameters():
            parameter.data = self.host[parameter]


# --- the transformer -----------------------------------------------------------------------------------------------------------


def load_transformer(path, config, qkv_layout, offload=False):
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.loaders.single_file_utils import convert_minimax_h3_transformer_checkpoint_to_diffusers

    tiny = load("make-tiny-minimax-h3")
    started = time.time()
    from gguf import GGUFReader

    curve = next(t for t in GGUFReader(path).tensors if t.name == "adaln_t_table")
    curve_dim = int(curve.shape[0])
    hidden = config["hidden_size"]
    settings = {k: v for k, v in config.items() if not k.startswith("_")}
    settings["time_embed_dim"] = curve_dim
    torch.set_default_dtype(torch.float16)
    with torch.device("cpu" if offload else DEVICE):
        model = MiniMaxH3Transformer3DModel(**settings).eval()
    torch.set_default_dtype(torch.float32)
    model.requires_grad_(False)
    if offload:
        for name, module in model.named_children():
            if name != "transformer_blocks":
                module.to(DEVICE)
    parameters = dict(model.named_parameters())
    loaded = set()
    table = None
    # One tensor at a time onto the GPU (the whole model does not fit in host memory beside everything else).
    for name, value, _ in gguf_tensors(path):
        if name == "adaln_t_table":
            table = value
            continue
        if name == "rope.inv_freq":
            continue
        dtype = torch.bfloat16 if name.endswith("norm.weight") or name.startswith("condition_proj.") else torch.float16
        converted = convert_minimax_h3_transformer_checkpoint_to_diffusers({name: value.to(DEVICE)}, settings, qkv_layout=qkv_layout)
        for key, tensor in converted.items():
            target = parameters[key]
            assert tuple(target.shape) == tuple(tensor.shape), (key, target.shape, tensor.shape)
            target.data = tensor.to("cpu" if offload and key.startswith("transformer_blocks.") else DEVICE, dtype)
            loaded.add(key)
        del value, converted
        if offload:
            torch.cuda.empty_cache()
    missing = [k for k in parameters if k not in loaded and not k.startswith("time_embedder.")]
    assert not missing, missing
    # Everything but the 50 blocks at f32 for good; the blocks at their storage dtype, upcast while they run.
    for name, module in model.named_children():
        if name != "transformer_blocks":
            module.float()
    if offload:
        OffloadedF32(model.transformer_blocks)
    else:
        F32WhileRunning(model.transformer_blocks)
    model.time_proj = torch.nn.Identity()
    model.time_embedder = tiny.CurveTime(table.to(DEVICE))
    for block in model.transformer_blocks:
        linear = block.adaln_proj.linear
        block.adaln_proj.forward = lambda temb, linear=linear: linear(temb.to(linear.weight.dtype)).view(-1, 6 * hidden).chunk(6, dim=-1)
    norm_out = model.norm_out

    def final(hidden_states, temb, timestep_indices):
        shift, scale = norm_out.linear(temb).chunk(2, dim=-1)
        return norm_out.norm(hidden_states) * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)

    norm_out.forward = final
    print(f"transformer {os.path.basename(path)} ({qkv_layout}) loaded in {time.time() - started:.0f} s, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on the GPU", flush=True)
    return model


# --- the text encoder ----------------------------------------------------------------------------------------------------------


def load_text_encoder(path, config_folder):
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    started = time.time()
    config = AutoConfig.from_pretrained(config_folder)
    config.text_config.num_hidden_layers = TE_LAYERS
    torch.set_default_dtype(torch.float16)
    with torch.device(DEVICE):
        model = Qwen3VLForConditionalGeneration(config).eval()
    torch.set_default_dtype(torch.float32)
    model.requires_grad_(False)
    parameters = dict(model.named_parameters())
    loaded = set()
    for name, value, _ in gguf_tensors(path):
        key = "model.visual." + name[len("visual."):] if name.startswith("visual.") else "model.language_model." + name[len("model."):]
        target = parameters[key]
        if tuple(target.shape) != tuple(value.shape):
            value = value.reshape(target.shape)  # the GGUF's patch embedding folded to 4-D
        target.data = value.to(DEVICE, torch.float32 if key.startswith("model.visual.") or "embed_tokens" in key else torch.float16)
        loaded.add(key)
    # No final norm and no head in the cut file: the state after layer 50 is taken before them.
    missing = [k for k in parameters if k not in loaded and not k.startswith("lm_head.") and k != "model.language_model.norm.weight"]
    assert not missing, missing
    language = model.model.language_model
    for name, module in language.named_children():
        if name != "layers":
            module.float()
    model.model.visual.float()
    F32WhileRunning(language.layers)
    print(f"text encoder loaded in {time.time() - started:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the GPU", flush=True)
    return model


def presentation(tokenizer, processor, prompt, presented, with_vision=False):
    """diffusers' presentation of a request: token ids, modality tags (and the processed pictures with with_vision)."""
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

    vision = {}
    if presented:
        step = MiniMaxH3Ref2VATextEncoderStep()
        vision, image_counts, video_counts, timestamps = step._gather_vision_features(processor, presented, FPS)
        ids, tags = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tokenizer, prompt, presented, image_counts, video_counts, timestamps)
    else:
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        tags = [TEXT_TAG] * len(ids)
    return (ids, tags, vision) if with_vision else (ids, tags)


def encode_text(model, tokenizer, processor, prompt, presented):
    ids, tags, vision = presentation(tokenizer, processor, prompt, presented, with_vision=True)
    input_ids = torch.tensor([ids], device=DEVICE)
    vision = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in vision.items()}
    if vision:
        vision["mm_token_type_ids"] = ((input_ids == tokenizer.convert_tokens_to_ids("<|image_pad|>")).long()
                                       + 2 * (input_ids == tokenizer.convert_tokens_to_ids("<|video_pad|>")).long())
        vision["pixel_values"] = vision["pixel_values"].float()
    captured = {}

    def hook(module, args, output):
        captured["state"] = (output[0] if isinstance(output, tuple) else output).detach()

    handle = model.model.language_model.layers[TE_LAYERS - 1].register_forward_hook(hook)
    try:
        model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False, **vision)
    finally:
        handle.remove()
    return ids, tags, captured["state"][0].float().cpu()


# --- media ---------------------------------------------------------------------------------------------------------------------


def picture(name, width, height):
    """A picture at exactly width x height (PIL Lanczos; the zoomed variant is the centre 70 % first)."""
    from PIL import Image

    image = Image.open(os.path.expanduser(PICTURES[name.replace("-zoom", "")])).convert("RGB")
    if name.endswith("-zoom"):
        w, h = image.size
        image = image.crop((round(w * 0.15), round(h * 0.15), round(w * 0.85), round(h * 0.85)))
    # Cover-crop to the aspect ratio, then resize.
    scale = max(width / image.size[0], height / image.size[1])
    size = (max(width, round(image.size[0] * scale)), max(height, round(image.size[1] * scale)))
    image = image.resize(size, Image.Resampling.LANCZOS)
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    return image.crop((left, top, left + width, top + height))


def chord(seconds, rate):
    """A stereo chord with a soft attack [2, S]."""
    t = torch.arange(int(seconds * rate), dtype=torch.float64) / rate
    envelope = torch.clamp(t * 8, max=1.0) * torch.exp(-0.8 * t)
    left = sum(torch.sin(2 * math.pi * f * t) / (i + 1) for i, f in enumerate((261.63, 329.63, 392.0)))
    right = sum(torch.sin(2 * math.pi * f * t) / (i + 1) for i, f in enumerate((196.0, 246.94, 293.66)))
    return (0.25 * envelope * torch.stack([left, right])).float()


# --- the run -------------------------------------------------------------------------------------------------------------------


def prepare(name, case, reference, rate):
    """The case's media in packed order (written as the engine reads them) and what the text encoder is shown."""
    from PIL import Image

    keyframes, visual, presented, media, sounds = [], [], [], [], []
    for i, key in enumerate(case["keyframes"]):
        image = picture(key, case["width"], case["height"])
        pixels = torch.from_numpy(np.array(image))
        reference.add(f"{name}_image_{i}", pixels)
        visual.append(pixels.permute(2, 0, 1)[None, :, None])
        presented.append(SimpleNamespace(kind="image", has_audio=False, image=image))
        media.append(dict(kind="keyframe", image=i))
    references = []
    images = len(case["keyframes"])
    for entry in case["references"]:
        item = dict(kind=entry["kind"])
        if entry["kind"] == "image":
            image = picture(entry["picture"], REFERENCE_EDGE, REFERENCE_EDGE)
            pixels = torch.from_numpy(np.array(image))
            reference.add(f"{name}_image_{images}", pixels)
            visual.append(pixels.permute(2, 0, 1)[None, :, None])
            presented.append(SimpleNamespace(kind="image", has_audio=False, image=image))
            item["image"] = images
            images += 1
            references.append(SimpleNamespace(kind="image", has_audio=False))
        else:
            waveform = chord(entry["seconds"], rate)
            reference.add(f"{name}_sound_{len(sounds)}", waveform.t())
            item["sound"] = len(sounds)
            sounds.append(waveform)
            presented.append(SimpleNamespace(kind="audio", has_audio=True))
            references.append(SimpleNamespace(kind="audio", has_audio=True))
        media.append(item)
    return SimpleNamespace(visual=visual, presented=presented, media=media, sounds=sounds, references=references)


def run(args):
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as bd
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from diffusers.utils.torch_utils import randn_tensor
    from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor

    tiny_h3 = load("make-tiny-minimax-h3")
    vae_tool = load("make-tiny-minimax-h3-vae")
    pipeline_tool = load("make-tiny-minimax-h3-pipeline")
    root = os.path.expanduser(args.root)
    diffusers_folder = os.path.join(root, "diffusers")
    reference = tiny_h3.Reference(args.out)
    names = args.cases.split(",")
    states = {}
    timings = {}

    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(os.path.join(diffusers_folder, "audio_vae"), torch_dtype=torch.float32).to(DEVICE).eval()
    rate = audio_vae.config.sampling_rate
    prepared = {name: prepare(name, CASES[name], reference, rate) for name in names}

    # 1. The text encoder, for every case at once (it does not fit beside the transformer).
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    processor = SimpleNamespace(image_processor=AutoImageProcessor.from_pretrained(args.tokenizer),
                                video_processor=AutoVideoProcessor.from_pretrained(args.tokenizer))
    text_encoder = None if args.reuse_context else load_text_encoder(os.path.join(root, "text_encoders", args.text_encoder), os.path.join(diffusers_folder, "text_encoder"))
    with torch.no_grad():
        for name in names:
            if args.reuse_context:
                # The states of an earlier run (index.json and <case>_context.f32 of OUT); the presentation is rebuilt for the tags.
                ids, tags = presentation(tokenizer, processor, CASES[name]["prompt"], prepared[name].presented)
                context = torch.from_numpy(np.fromfile(os.path.join(args.out, f"{name}_context.f32"), dtype="<f4")).reshape(len(ids), -1)
                reference.add(f"{name}_context", context)
                states[name] = SimpleNamespace(ids=ids, tags=tags, context=context)
                continue
            started = time.time()
            ids, tags, context = encode_text(text_encoder, tokenizer, processor, CASES[name]["prompt"], prepared[name].presented)
            timings[f"{name}_text"] = time.time() - started
            reference.add(f"{name}_context", context)
            states[name] = SimpleNamespace(ids=ids, tags=tags, context=context)
            print(f"{name}: {len(ids)} text-encoder rows ({tags.count(VIDEO_TAG)} vision), context RMS {context.pow(2).mean().sqrt():.3f}", flush=True)
    if text_encoder is not None:
        del text_encoder
    free()

    # 2. Conditioning latents and noise (one generator per case, the posterior's under seed 42 as the pipeline's).
    vae = AutoencoderKLMiniMaxH3.from_pretrained(os.path.join(diffusers_folder, "vae"), torch_dtype=torch.float32).to(DEVICE).eval()
    vae_tool.configure_tiling(vae, 256, 64)
    channels = vae.config.latent_channels
    audio_channels = audio_vae.config.latent_channels
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    audio_mean = torch.tensor(audio_vae.config.latents_mean)
    audio_std = torch.tensor(audio_vae.config.latents_std)
    with torch.no_grad():
        for name in names:
            case, media, state = CASES[name], prepared[name], states[name]
            generator = torch.Generator().manual_seed(2341)
            scheduler = MiniMaxH3Scheduler(shift=12.0)
            latent_frames = (case["frames"] - 5) // 17 * 5 + 2
            latent_height, latent_width = case["height"] // 16, case["width"] // 16
            audio_latents = round(case["frames"] / FPS * 40)
            condition_latents, condition_rows, audio_condition_rows = [], [], []
            for i, pixels in enumerate(media.visual):
                condition = encode_vae_condition(vae, pixels.to(DEVICE), vae_tool.PIXEL_MEAN, vae_tool.PIXEL_STD, ENCODE_SEED).float().cpu()
                reference.add(f"{name}_posterior_{i}", randn_tensor(condition.shape, generator=torch.Generator().manual_seed(ENCODE_SEED), dtype=torch.float32)[0])
                noise = randn_tensor(condition.shape, generator=generator, dtype=torch.float32)
                reference.add(f"{name}_condition_{i}", noise[0])
                condition_latents.append(condition)
                condition_rows.append(bd.patchify_video_latents(scheduler.scale_noise(condition, torch.tensor(CONDITION_LEVEL), noise), PATCH))
            for waveform in media.sounds:
                posterior = audio_vae.encode(waveform[:, None].to(DEVICE), return_dict=False)[0]
                encoded = posterior.mode().float().cpu().transpose(1, 2)
                audio_condition_rows.append(((encoded - audio_mean) / audio_std).reshape(-1, audio_channels))
            tags = torch.tensor(state.tags, dtype=torch.long)
            if case["references"]:
                packed = bd.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
                    tags, media.references, condition_latents, audio_condition_rows, latent_frames, latent_height, latent_width, audio_latents,
                    PATCH, 2, AUDIO_TAG, VIDEO_TAG)
            else:
                anchors = ("first", "last")[:len(case["keyframes"])]
                packed = bd.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
                    tags, latent_frames, latent_height, latent_width, audio_latents, PATCH, 2, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=anchors)
            noise = randn_tensor((1, channels, latent_frames, latent_height, latent_width), generator=generator, dtype=torch.float32)
            audio_noise = randn_tensor((audio_latents * 2, audio_channels), generator=generator, dtype=torch.float32)
            reference.add(f"{name}_noise", noise[0])
            reference.add(f"{name}_audio_noise", audio_noise)
            state.packed = packed
            if condition_rows:
                reference.add(f"{name}_condition_rows", torch.cat(condition_rows))
            if audio_condition_rows:
                reference.add(f"{name}_audio_condition_rows", torch.cat(audio_condition_rows))
            state.latents = torch.cat(condition_rows + [bd.patchify_video_latents(noise, PATCH)])
            state.audio_rows = torch.cat(audio_condition_rows + [audio_noise])
            state.shape = (latent_frames, latent_height, latent_width, audio_latents)
    if args.conditions_only:
        print("conditioning rows written")
        return
    vae.cpu()
    free()

    # 3. The denoising loops, one transformer at a time.
    config = json.load(open(os.path.join(diffusers_folder, "transformer", "config.json")))
    for variant in ("fl2va", "ref2va"):
        todo = [name for name in names if CASES[name]["variant"] == variant]
        if not todo:
            continue
        transformer = load_transformer(os.path.join(root, "diffusion_models", f"minimax_h3_{variant}_pruned-{args.quant}.gguf"), config, args.qkv_layout, args.offload)
        with torch.no_grad():
            for name in todo:
                state = states[name]
                position_ids, token_tags, video_indices, audio_indices, text_indices, condition_video, condition_audio = state.packed
                latent_frames, latent_height, latent_width, audio_latents = state.shape
                scheduler, audio_scheduler = MiniMaxH3Scheduler(shift=12.0), MiniMaxH3Scheduler(shift=3.0)
                scheduler.set_timesteps(POINTS)
                audio_scheduler.set_timesteps(POINTS)
                latents, audio_rows = state.latents.clone(), state.audio_rows.clone()
                started = time.time()
                for i, (t, audio_t) in enumerate(zip(scheduler.timesteps, audio_scheduler.timesteps)):
                    timesteps, timestep_indices = bd.MiniMaxH3SetTimestepsStep.build_row_timesteps(
                        video_indices, audio_indices, condition_video, condition_audio, text_indices.numel(),
                        float(t), float(audio_t), max(float(t), CONDITION_LEVEL), 1.0)
                    video_pred, audio_pred = transformer(
                        hidden_states=latents[None].to(DEVICE), audio_hidden_states=audio_rows[None].to(DEVICE),
                        encoder_hidden_states=state.context[None].to(DEVICE), timestep=timesteps.to(DEVICE), timestep_indices=timestep_indices.to(DEVICE),
                        token_tags=token_tags.to(DEVICE), position_ids=position_ids.to(DEVICE), video_indices=video_indices.to(DEVICE),
                        audio_indices=audio_indices.to(DEVICE), text_indices=text_indices.to(DEVICE), return_dict=False)
                    video_pred, audio_pred = video_pred.float().cpu(), audio_pred.float().cpu()
                    if i == 0:
                        reference.add(f"{name}_step0_prediction", -pipeline_tool.unpatchify(video_pred[0, condition_video:], channels, latent_frames, latent_height, latent_width))
                        reference.add(f"{name}_step0_audio_prediction", -audio_pred[0, condition_audio:])
                    latents[condition_video:] = scheduler.step(video_pred[0, condition_video:], t, latents[condition_video:], return_dict=False)[0]
                    audio_rows[condition_audio:] = audio_scheduler.step(audio_pred[0, condition_audio:], audio_t, audio_rows[condition_audio:], return_dict=False)[0]
                timings[f"{name}_denoise"] = time.time() - started
                state.final = pipeline_tool.unpatchify(latents[condition_video:], channels, latent_frames, latent_height, latent_width)
                state.final_audio = audio_rows[condition_audio:]
                reference.add(f"{name}_latent", state.final)
                reference.add(f"{name}_audio_latent", state.final_audio)
                print(f"{name}: denoised in {timings[f'{name}_denoise']:.1f} s, latent RMS {state.final.pow(2).mean().sqrt():.4f}", flush=True)
        del transformer
        free()

    # 4. Decode.
    vae.to(DEVICE)
    with torch.no_grad():
        for name in names:
            state, case = states[name], CASES[name]
            latent_frames, _, _, audio_latents = state.shape
            video = vae.decode((state.final[None] * latents_std + latents_mean).to(DEVICE), return_dict=False)[0].float().cpu()
            pixel_mean = torch.tensor(vae_tool.PIXEL_MEAN).view(1, -1, 1, 1, 1)
            pixel_std = torch.tensor(vae_tool.PIXEL_STD).view(1, -1, 1, 1, 1)
            video = (video * pixel_std + pixel_mean).clamp(0, 1)
            assert video.shape[2] == case["frames"], video.shape
            reference.add(f"{name}_frames", video[0].permute(1, 0, 2, 3))
            by_channel = state.final_audio.reshape(2, audio_latents, audio_channels).permute(0, 2, 1)
            waveform = audio_vae.decode((by_channel * audio_std.view(1, -1, 1) + audio_mean.view(1, -1, 1)).to(DEVICE), return_dict=False)[0]
            reference.add(f"{name}_audio", waveform.float().cpu().reshape(2, -1).t())
            write_preview(video[0].permute(1, 2, 3, 0), os.path.join(args.out, f"{name}_reference.png"))

    cases = {}
    for name in names:
        case, state = CASES[name], states[name]
        latent_frames, latent_height, latent_width, audio_latents = state.shape
        cases[name] = dict(variant=case["variant"], prompt=case["prompt"], tokens=state.ids, text_rows=len(state.ids),
                           vision_rows=state.tags.count(VIDEO_TAG), height=case["height"], width=case["width"], frames=case["frames"],
                           latent_frames=latent_frames, audio_latents=audio_latents, points=POINTS, media=prepared[name].media,
                           condition_video_rows=state.packed[5], condition_audio_rows=state.packed[6])
    # A run of some cases keeps the others of an earlier run.
    previous_path = os.path.join(args.out, "index.json")
    if os.path.exists(previous_path):
        previous = json.load(open(previous_path))
        reference.index = {**previous.get("tensors", {}), **reference.index}
        cases = {**previous.get("cases", {}), **cases}
        timings = {**previous.get("timings", {}), **timings}
    reference.save(dict(cases=cases, sample_rate=rate, hop=audio_vae.hop_length, condition_level=CONDITION_LEVEL, quant=args.quant,
                        text_encoder=args.text_encoder, qkv_layout=args.qkv_layout, timings=timings, reference_edge=REFERENCE_EDGE))
    print(f"wrote {args.out}")


def write_preview(frames, path):
    """Frames 0, middle and last side by side, [F, H, W, 3] in [0, 1]."""
    from PIL import Image

    picks = [0, frames.shape[0] // 2, frames.shape[0] - 1]
    strip = torch.cat([frames[i] for i in picks], dim=1)
    Image.fromarray((strip.numpy() * 255).round().astype(np.uint8)).save(path)


def layout_check(args):
    """One denoiser evaluation on a noised clean latent, both qkv layouts: how much of the noise each removes."""
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as bd

    vae_tool = load("make-tiny-minimax-h3-vae")
    pipeline_tool = load("make-tiny-minimax-h3-pipeline")
    root = os.path.expanduser(args.root)
    diffusers_folder = os.path.join(root, "diffusers")
    # The text-only request's context and canvas; the clean video is the cathedral pushed in over 22 frames.
    index = json.load(open(os.path.join(args.out, "index.json")))
    case = index["cases"]["t2va"]
    context = torch.from_numpy(np.fromfile(os.path.join(args.out, "t2va_context.f32"), dtype="<f4")).reshape(case["text_rows"], -1)
    first = torch.from_numpy(np.array(picture("cathedral", case["width"], case["height"]))).float()
    last = torch.from_numpy(np.array(picture("cathedral-zoom", case["width"], case["height"]))).float()
    weights = torch.linspace(0, 1, case["frames"]).view(-1, 1, 1, 1)
    clip = ((1 - weights) * first + weights * last).round().clamp(0, 255).to(torch.uint8)
    vae = AutoencoderKLMiniMaxH3.from_pretrained(os.path.join(diffusers_folder, "vae"), torch_dtype=torch.float32).to(DEVICE).eval()
    vae_tool.configure_tiling(vae, 256, 64)
    with torch.no_grad():
        pixels = clip.permute(3, 0, 1, 2)[None].float().div(255).to(DEVICE)
        mean = torch.tensor(vae_tool.PIXEL_MEAN, device=DEVICE).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae_tool.PIXEL_STD, device=DEVICE).view(1, -1, 1, 1, 1)
        moments = vae.encode((pixels - mean) / std, return_dict=False)[0].mode().float().cpu()
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    clean = (moments - latents_mean) / latents_std
    del vae
    free()
    channels, latent_frames, latent_height, latent_width = clean.shape[1:]
    audio_latents = case["audio_latents"]
    tags = torch.tensor([TEXT_TAG] * case["text_rows"])
    packed = bd.MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, latent_frames, latent_height, latent_width, audio_latents, PATCH, 2,
                                                                 AUDIO_TAG, VIDEO_TAG, keyframe_anchors=())
    position_ids, token_tags, video_indices, audio_indices, text_indices, condition_video, condition_audio = packed
    generator = torch.Generator().manual_seed(7)
    noise = torch.randn(clean.shape, generator=generator)
    audio = torch.randn(audio_latents * 2, 32, generator=generator)
    config = json.load(open(os.path.join(diffusers_folder, "transformer", "config.json")))
    results = {}
    for layout in ("stacked", "interleaved"):
        transformer = load_transformer(os.path.join(root, "diffusion_models", f"minimax_h3_fl2va_pruned-{args.quant}.gguf"), config, layout)
        results[layout] = {}
        with torch.no_grad():
            for sigma in (0.3, 0.6, 0.9):
                noised = (1 - sigma) * clean + sigma * noise
                timesteps, timestep_indices = bd.MiniMaxH3SetTimestepsStep.build_row_timesteps(
                    video_indices, audio_indices, 0, 0, text_indices.numel(), 1 - sigma, 0.0, 1.0, 1.0)
                video_pred, _ = transformer(
                    hidden_states=bd.patchify_video_latents(noised, PATCH)[None].to(DEVICE), audio_hidden_states=audio[None].to(DEVICE),
                    encoder_hidden_states=context[None].to(DEVICE), timestep=timesteps.to(DEVICE), timestep_indices=timestep_indices.to(DEVICE),
                    token_tags=token_tags.to(DEVICE), position_ids=position_ids.to(DEVICE), video_indices=video_indices.to(DEVICE),
                    audio_indices=audio_indices.to(DEVICE), text_indices=text_indices.to(DEVICE), return_dict=False)
                velocity = pipeline_tool.unpatchify(video_pred[0].float().cpu(), channels, latent_frames, latent_height, latent_width)[None]
                # The model's output is data - noise (the scheduler steps x + (sigma_next - sigma) * (-output)): x0 = x + sigma * output.
                estimate = noised + sigma * velocity
                error = ((estimate - clean).pow(2).mean() / clean.pow(2).mean()).sqrt().item()
                baseline = ((noised - clean).pow(2).mean() / clean.pow(2).mean()).sqrt().item()
                results[layout][str(sigma)] = dict(x0_relative_error=error, noised_relative_error=baseline)
                print(f"{layout} sigma {sigma}: x0 estimate relative error {error:.3f} (noised input {baseline:.3f})", flush=True)
        del transformer
        free()
    with open(os.path.join(args.out, "layout-check.json"), "w") as f:
        json.dump(results, f, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="~/models/video/MiniMax-H3")
    parser.add_argument("--quant", default="Q4_K", help="the transformer files' quantization (minimax_h3_*_pruned-<Q>.gguf)")
    parser.add_argument("--text-encoder", default="qwen3vl_32b_minimax_h3-Q4_K_M.gguf")
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/hf/Qwen3-VL-32B-Instruct-tokenizer"))
    parser.add_argument("--cases", default="t2va,fl2va,ref2va")
    parser.add_argument("--qkv-layout", default="stacked", choices=["stacked", "interleaved"])
    parser.add_argument("--layout-check", action="store_true")
    parser.add_argument("--conditions-only", action="store_true", help="stop after the conditioning rows (no transformer, nothing saved to index.json)")
    parser.add_argument("--offload", action="store_true", help="keep the transformer blocks in host memory (a GPU with ~20 GB free suffices; slower)")
    parser.add_argument("--reuse-context", action="store_true", help="take the text encoder's states from OUT (an earlier run) instead of running it")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    args.out = os.path.expanduser(args.out or os.path.join(args.root, f"reference-{args.quant}"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.layout_check:
        layout_check(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
