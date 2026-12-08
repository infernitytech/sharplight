#!/usr/bin/env python3
"""Creates a complete tiny random MiniMax H3 pipeline and diffusers reference runs for the video-generation tests.

The parts are those of the other tiny tools, with widths that fit together (the transformer's latent channels are the VAEs', its text
width the encoder's), in ComfyUI's folder layout. Written to OUT (default ~/models/video/tiny-random-minimax-h3-pipeline):

  diffusion_models/minimax_h3_fl2va_tiny.safetensors     the transformer; the first / last frame checkpoint by its name
  diffusion_models/minimax_h3_ref2va_tiny.safetensors    the same weights; the reference checkpoint by its name
  text_encoders/qwen3vl_tiny_minimax_h3.safetensors      a tiny Qwen3-VL cut after CUT layers (tools/make-tiny-minimax-h3-text-encoder.py)
  vae/minimax_h3_video_vae_tiny.safetensors              the video VAE (tools/make-tiny-minimax-h3-vae.py)
  vae/minimax_h3_audio_vae_tiny.safetensors              the audio VAE (tools/make-tiny-minimax-h3-audio-vae.py)
  reference/index.json, reference/*.f32                  per case: the request's media, every noise tensor and the results

Four requests run end to end with fixed noise, each through diffusers' own pieces in the order of its modular pipeline
(modular_pipelines/minimax_h3): the text encoder's hidden_states[CUT] of the prompt (tokenized verbatim), encode_vae_condition and the
scheduler's scale_noise for the visual conditions, the audio VAE's posterior mean for reference sound, the layout and row-timestep
builders of the pipeline blocks, MiniMaxH3Transformer3DModel, two MiniMaxH3Scheduler instances (shift 12 for video, 3 for audio) and the
decode steps:

  t2va     the prompt alone
  fl2va    a first and a last keyframe at the canvas size
  ref2va   a reference picture and a reference audio clip
  ref2va_video   a reference video with its soundtrack

Keyframes, reference pictures, reference videos and the labels of reference sound are presented to the text encoder as the pipeline
does (diffusers' _gather_vision_features and _build_presentation, transformers' Qwen3-VL image and video processors, mm_token_type_ids):
a reference video as "<Audio 1>: " (its soundtrack), "<Video 1>: " and one "<t seconds>" + vision block per pair of the frames sampled
at 2 fps (#2376). Everything after the text rows is the pipeline's in every case.

Reference tensors per case: <case>_noise [C, T, h, w], <case>_audio_noise [2N, Ca], per visual condition i
<case>_posterior_<i> / <case>_condition_<i> (the posterior sample's noise under seed 42 and the augmentation noise), the media
(<case>_image_<i> [H, W, 3] in 0..255, <case>_video_<i> [F, H, W, 3], <case>_sound_<i> [S, 2] interleaved), and the results
<case>_latent [C, T, h, w], <case>_audio_latent [2N, Ca], <case>_frames [F, 3, H, W] in [0, 1], <case>_audio [S, 2] interleaved.

Requires torch, diffusers >= 0.43, transformers and safetensors (~/venvs/diffusers), and Qwen3-VL's tokenizer and preprocessor
configuration (--tokenizer: tokenizer.json, tokenizer_config.json, preprocessor_config.json and video_preprocessor_config.json of
Qwen/Qwen3-VL-32B-Instruct; without the last, the video processor takes tools/make-tiny-minimax-h3-text-encoder.py's VIDEO_PROCESSOR,
the same values).
"""

import argparse
import importlib.util
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = (1, 2, 2)
VIDEO_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2
CONDITION_LEVEL = 0.999
ENCODE_SEED = 42
POINTS = 5
FPS = 24

# name -> prompt, canvas (height, width) in pixels, frames, keyframes, references
CASES = {
    "t2va": dict(prompt="A red fox runs through fresh snow.", height=64, width=96, frames=22, keyframes=0, references=[]),
    "fl2va": dict(prompt="The camera slowly circles a lighthouse at dusk, waves crash below.", height=64, width=96, frames=22, keyframes=2, references=[]),
    "ref2va": dict(
        prompt="The woman from the picture sings the melody on a small stage.",
        height=64,
        width=64,
        frames=22,
        keyframes=0,
        references=[dict(kind="image", height=96, width=64), dict(kind="audio", sound=500)],
    ),
    "ref2va_video": dict(
        prompt="The dancer from the video keeps moving to the same music in a neon-lit street.",
        height=64,
        width=64,
        frames=22,
        keyframes=0,
        references=[dict(kind="video", height=64, width=64, frames=22, sound=800)],
    ),
}


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def smooth_pixels(generator, frames, height, width):
    """Smooth random uint8 frames [F, H, W, 3]."""
    coarse = torch.rand(1, 3, max(frames // 4, 1) + 1, height // 8 + 1, width // 8 + 1, generator=generator)
    pixels = torch.nn.functional.interpolate(coarse, size=(frames, height, width), mode="trilinear", align_corners=True)
    return (pixels[0] * 255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()


def sound(generator, samples, rate):
    """A stereo test tone with a little noise [2, S]."""
    t = torch.arange(samples) / rate
    left = 0.4 * torch.sin(2 * torch.pi * 110 * t) + 0.05 * torch.randn(samples, generator=generator)
    right = 0.3 * torch.sin(2 * torch.pi * 170 * t) + 0.05 * torch.randn(samples, generator=generator)
    return torch.stack([left, right]).to(torch.float32)


def build_text_encoder(te, folder):
    from safetensors.torch import save_file
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(2339)
    half = te.HEAD_DIM // 2
    rest = half * 20 // 64
    config = Qwen3VLConfig(
        text_config=dict(hidden_size=te.HIDDEN, intermediate_size=te.INTERMEDIATE, num_hidden_layers=te.LAYERS, num_attention_heads=te.HEADS,
                         num_key_value_heads=te.KV_HEADS, head_dim=te.HEAD_DIM, vocab_size=te.VOCAB, rms_norm_eps=1e-6, rope_theta=5e6,
                         rope_scaling=dict(rope_type="default", mrope_section=[half - 2 * rest, rest, rest], mrope_interleaved=True)),
        # A narrow tower shaped like Qwen3-VL-32B's where the file's shapes say nothing (27 blocks: 16 heads, DeepStack [8, 16, 24]).
        vision_config=dict(depth=27, hidden_size=128, intermediate_size=256, num_heads=16, out_hidden_size=te.HIDDEN,
                           deepstack_visual_indexes=[8, 16, 24], num_position_embeddings=64, patch_size=16, temporal_patch_size=2,
                           spatial_merge_size=2, hidden_act="gelu_pytorch_tanh"))
    model = Qwen3VLForConditionalGeneration(config).eval()
    with torch.no_grad():
        for key, parameter in model.state_dict().items():
            name = te.released_name(key)
            if name.endswith("norm.weight") and parameter.ndim == 1:
                parameter.copy_(1.0 + 0.3 * torch.randn(parameter.shape))
            elif parameter.ndim == 1:
                parameter.copy_(0.2 * torch.randn(parameter.shape))
            elif name == "model.embed_tokens.weight":
                parameter.copy_(torch.randn(parameter.shape))
            else:
                parameter.copy_(torch.randn(parameter.shape) / parameter[0].numel() ** 0.5)
    state = {}
    for key, value in model.state_dict().items():
        name = te.released_name(key)
        layer = name.split(".")[2] if name.startswith("model.layers.") else None
        if name.startswith("lm_head.") or name == "model.norm.weight" or (layer is not None and int(layer) >= te.CUT):
            continue
        state[name] = value.detach().to(torch.float32).contiguous()
    os.makedirs(folder, exist_ok=True)
    save_file(state, os.path.join(folder, "qwen3vl_tiny_minimax_h3.safetensors"))
    return model


def build_video_vae(vae, folder):
    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(2339)
    mean = (0.5 * torch.randn(vae.LATENT, generator=generator)).tolist()
    std = (0.5 + torch.rand(vae.LATENT, generator=generator)).tolist()
    config = vae.CONFIG
    model = AutoencoderKLMiniMaxH3(**config, latents_mean=tuple(mean), latents_std=tuple(std)).eval()
    vae.randomize(model, generator)
    vae.configure_tiling(model, 0, 0)
    metadata = {
        "minimax_h3_video_vae": json.dumps({
            "latents_mean": mean,
            "latents_std": std,
            "vae_clip_length": config["clip_length"],
            "vae_token_drop": config["token_drop"],
            "source_config": {
                "space_down": list(config["spatial_downsample_factors"]),
                "time_down": list(config["temporal_downsample_factors"]),
                "padding_mode": "reflect",
                "pixel_norm_type": "imagenet",
                "vit_decoder_kwargs": {
                    "dim_head": config["decoder_attention_head_dim"],
                    "heads": config["decoder_num_attention_heads"],
                    "num_layers": config["decoder_num_layers"],
                    "rope_dim_ratio": config["decoder_rope_dim_ratio"],
                    "rope_theta": config["decoder_rope_theta"],
                },
            },
        })
    }
    os.makedirs(folder, exist_ok=True)
    save_file(vae.original_state(model), os.path.join(folder, "minimax_h3_video_vae_tiny.safetensors"), metadata=metadata)
    return model


def build_audio_vae(avae, folder):
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(2339)
    model = AutoencoderKLMiniMaxH3Audio(**avae.TINY).eval()
    avae.randomize(model, generator)
    channels = avae.TINY["latent_channels"]
    mean = 0.3 * torch.randn(channels, generator=generator)
    std = 0.8 + 0.6 * torch.rand(channels, generator=generator)
    model.register_to_config(latents_mean=mean.tolist(), latents_std=std.tolist())
    folded = avae.folded_state(model)
    folded["latents_mean"] = mean
    folded["latents_std"] = std
    os.makedirs(folder, exist_ok=True)
    save_file(folded, os.path.join(folder, "minimax_h3_audio_vae_tiny.safetensors"),
              metadata={"minimax_h3_audio_vae": avae.comfy_metadata(avae.TINY, mean.tolist(), std.tolist())})
    return model


def unpatchify(rows, channels, frames, height, width):
    x = rows.reshape(frames, height // 2, width // 2, channels, 1, 2, 2)
    return x.permute(3, 0, 4, 1, 5, 2, 6).reshape(channels, frames, height, width)


def run_case(name, case, parts, reference, generator):
    from diffusers import MiniMaxH3Scheduler
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as bd
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep, encode_vae_condition
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import align_num_frames
    from diffusers.utils.torch_utils import randn_tensor
    from PIL import Image

    transformer, text_encoder, vae, audio_vae, tokenizer, processor, te, vae_tool = parts
    channels = vae.config.latent_channels
    audio_channels = audio_vae.config.latent_channels
    rate = audio_vae.config.sampling_rate
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    audio_mean = torch.tensor(audio_vae.config.latents_mean)
    audio_std = torch.tensor(audio_vae.config.latents_std)
    frames = align_num_frames(case["frames"], 17, 5)
    latent_frames = (frames - 5) // 17 * 5 + 2
    latent_height, latent_width = case["height"] // 16, case["width"] // 16
    audio_latents = round(frames / FPS * 40)
    scheduler, audio_scheduler = MiniMaxH3Scheduler(shift=12.0), MiniMaxH3Scheduler(shift=3.0)

    # 1. The media, in packed order.
    media = []
    visual = []
    presented = []
    for i in range(case["keyframes"]):
        image = smooth_pixels(generator, 1, case["height"], case["width"])[0]
        reference.add(f"{name}_image_{i}", image)
        visual.append(image.permute(2, 0, 1)[None, :, None])
        presented.append(SimpleNamespace(kind="image", has_audio=False, image=Image.fromarray(image.numpy())))
        media.append(dict(kind="keyframe", image=i))
    references = []
    audio_condition_rows = []
    counts = dict(image=0, video=0, sound=0)
    for entry in case["references"]:
        kind = entry["kind"]
        item = dict(kind=kind)
        waveform = None
        if kind == "image":
            image = smooth_pixels(generator, 1, entry["height"], entry["width"])[0]
            reference.add(f"{name}_image_{counts['image']}", image)
            visual.append(image.permute(2, 0, 1)[None, :, None])
            item["image"] = counts["image"]
            counts["image"] += 1
        elif kind == "video":
            clip = smooth_pixels(generator, entry["frames"], entry["height"], entry["width"])
            reference.add(f"{name}_video_{counts['video']}", clip)
            snapped = max(1, (clip.shape[0] - 5) // 17) * 17 + 5
            visual.append(clip[:snapped].permute(3, 0, 1, 2)[None])
            item["video"] = counts["video"]
            counts["video"] += 1
        if entry.get("sound"):
            waveform = sound(generator, entry["sound"], rate)
            reference.add(f"{name}_sound_{counts['sound']}", waveform.t())
            item["sound"] = counts["sound"]
            counts["sound"] += 1
            posterior = audio_vae.encode(waveform[:, None], return_dict=False)[0]
            encoded = posterior.mode().float().transpose(1, 2)
            audio_condition_rows.append(((encoded - audio_mean) / audio_std).reshape(-1, audio_channels))
        references.append(SimpleNamespace(kind=kind, has_audio=waveform is not None))
        if kind == "image":
            presented.append(SimpleNamespace(kind="image", has_audio=False, image=Image.fromarray(image.numpy())))
        elif kind == "video":
            # The clip is already what before_encoder.py's _normalize_video_condition gives (24 fps, the canvas of its aspect ratio,
            # no longer than the generated video), so it is presented as it is.
            presented.append(SimpleNamespace(kind="video", has_audio=waveform is not None, frames=clip.numpy()))
        else:
            presented.append(SimpleNamespace(kind="audio", has_audio=True))
        media.append(item)

    # 2. The presentation and the text encoder's states: pictures, videos and sound labels, then the prompt verbatim.
    vision = {}
    if presented:
        step = MiniMaxH3Ref2VATextEncoderStep()
        vision, image_counts, video_counts, timestamps = step._gather_vision_features(processor, presented, FPS)
        ids, tag_list = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tokenizer, case["prompt"], presented, image_counts,
                                                                           video_counts, timestamps)
    else:
        ids = tokenizer(case["prompt"], add_special_tokens=False)["input_ids"]
        tag_list = [TEXT_TAG] * len(ids)
    input_ids = torch.tensor([ids])
    if vision:
        # The processor's create_mm_token_type_ids: 1 on image pads, 2 on video pads, 0 elsewhere.
        vision["mm_token_type_ids"] = ((input_ids == tokenizer.convert_tokens_to_ids("<|image_pad|>")).long()
                                       + 2 * (input_ids == tokenizer.convert_tokens_to_ids("<|video_pad|>")).long())
    outputs = text_encoder.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False, output_hidden_states=True, **vision)
    context = outputs.hidden_states[te.CUT][0].float()
    tags = torch.tensor(tag_list, dtype=torch.long)

    # 3. The conditioning latents. All noise but the posterior's comes from the one generator.

    condition_latents = []
    condition_rows = []
    for i, pixels in enumerate(visual):
        condition = encode_vae_condition(vae, pixels, vae_tool.PIXEL_MEAN, vae_tool.PIXEL_STD, ENCODE_SEED)
        reference.add(f"{name}_posterior_{i}", randn_tensor(condition.shape, generator=torch.Generator().manual_seed(ENCODE_SEED), dtype=torch.float32)[0])
        noise = randn_tensor(condition.shape, generator=generator, dtype=torch.float32)
        reference.add(f"{name}_condition_{i}", noise[0])
        noised = scheduler.scale_noise(condition, torch.tensor(CONDITION_LEVEL), noise)
        condition_latents.append(condition)
        condition_rows.append(bd.patchify_video_latents(noised, PATCH))

    # 4. The layout.
    if case["references"]:
        packed = bd.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            tags, references, condition_latents, audio_condition_rows, latent_frames, latent_height, latent_width, audio_latents,
            PATCH, 2, AUDIO_TAG, VIDEO_TAG)
    else:
        anchors = ("first", "last")[:case["keyframes"]]
        packed = bd.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            tags, latent_frames, latent_height, latent_width, audio_latents, PATCH, 2, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=anchors)
    position_ids, token_tags, video_indices, audio_indices, text_indices, condition_video, condition_audio = packed
    assert sum(rows.shape[0] for rows in condition_rows) == condition_video
    assert sum(rows.shape[0] for rows in audio_condition_rows) == condition_audio

    # 5. The noise: the video's as a latent tensor, the audio's in row layout.
    noise = randn_tensor((1, channels, latent_frames, latent_height, latent_width), generator=generator, dtype=torch.float32)
    audio_noise = randn_tensor((audio_latents * 2, audio_channels), generator=generator, dtype=torch.float32)
    reference.add(f"{name}_noise", noise[0])
    reference.add(f"{name}_audio_noise", audio_noise)
    latents = torch.cat(condition_rows + [bd.patchify_video_latents(noise, PATCH)])
    audio_rows = torch.cat(audio_condition_rows + [audio_noise])

    # 6. The loop over both schedules.
    scheduler.set_timesteps(POINTS)
    audio_scheduler.set_timesteps(POINTS)
    for i, (t, audio_t) in enumerate(zip(scheduler.timesteps, audio_scheduler.timesteps)):
        timesteps, timestep_indices = bd.MiniMaxH3SetTimestepsStep.build_row_timesteps(
            video_indices, audio_indices, condition_video, condition_audio, text_indices.numel(),
            float(t), float(audio_t), max(float(t), CONDITION_LEVEL), 1.0)
        video_pred, audio_pred = transformer(
            hidden_states=latents[None], audio_hidden_states=audio_rows[None], encoder_hidden_states=context[None],
            timestep=timesteps, timestep_indices=timestep_indices, token_tags=token_tags, position_ids=position_ids,
            video_indices=video_indices, audio_indices=audio_indices, text_indices=text_indices, return_dict=False)
        latents[condition_video:] = scheduler.step(video_pred[0, condition_video:].float(), t, latents[condition_video:], return_dict=False)[0]
        audio_rows[condition_audio:] = audio_scheduler.step(audio_pred[0, condition_audio:].float(), audio_t, audio_rows[condition_audio:], return_dict=False)[0]

    # 7. Decode.
    final = unpatchify(latents[condition_video:], channels, latent_frames, latent_height, latent_width)
    final_audio = audio_rows[condition_audio:]
    reference.add(f"{name}_latent", final)
    reference.add(f"{name}_audio_latent", final_audio)
    video = vae.decode(final[None] * latents_std + latents_mean, return_dict=False)[0]
    pixel_mean = torch.tensor(vae_tool.PIXEL_MEAN).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(vae_tool.PIXEL_STD).view(1, -1, 1, 1, 1)
    video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
    assert video.shape[2] == frames
    reference.add(f"{name}_frames", video[0].permute(1, 0, 2, 3))
    by_channel = final_audio.reshape(2, audio_latents, audio_channels).permute(0, 2, 1)
    waveform = audio_vae.decode(by_channel * audio_std.view(1, -1, 1) + audio_mean.view(1, -1, 1), return_dict=False)[0]
    reference.add(f"{name}_audio", waveform.float().reshape(2, -1).t())
    return dict(prompt=case["prompt"], tokens=ids, text_rows=len(ids), vision_rows=tag_list.count(VIDEO_TAG), height=case["height"], width=case["width"], frames=frames, latent_frames=latent_frames,
                audio_latents=audio_latents, points=POINTS, media=media, condition_video_rows=condition_video, condition_audio_rows=condition_audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.expanduser("~/models/video/tiny-random-minimax-h3-pipeline"))
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/hf/Qwen3-VL-32B-Instruct-tokenizer"))
    args = parser.parse_args()

    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file
    from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor, Qwen3VLVideoProcessor

    tiny_h3 = load("make-tiny-minimax-h3")
    te = load("make-tiny-minimax-h3-text-encoder")
    vae_tool = load("make-tiny-minimax-h3-vae")
    avae = load("make-tiny-minimax-h3-audio-vae")

    with torch.no_grad():
        text_encoder = build_text_encoder(te, os.path.join(args.out, "text_encoders"))
        vae = build_video_vae(vae_tool, os.path.join(args.out, "vae"))
        audio_vae = build_audio_vae(avae, os.path.join(args.out, "vae"))
        transformer = MiniMaxH3Transformer3DModel(**{
            **tiny_h3.CONFIG, "in_channels": vae.config.latent_channels, "audio_in_channels": audio_vae.config.latent_channels, "text_dim": te.HIDDEN}).eval()
        tiny_h3.randomize(transformer, torch.Generator().manual_seed(2339))
        folder = os.path.join(args.out, "diffusion_models")
        os.makedirs(folder, exist_ok=True)
        state = tiny_h3.original_state(transformer)
        save_file(state, os.path.join(folder, "minimax_h3_fl2va_tiny.safetensors"))
        save_file(state, os.path.join(folder, "minimax_h3_ref2va_tiny.safetensors"))

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        video_processor = (AutoVideoProcessor.from_pretrained(args.tokenizer)
                           if os.path.exists(os.path.join(args.tokenizer, "video_preprocessor_config.json"))
                           else Qwen3VLVideoProcessor(**te.VIDEO_PROCESSOR))
        processor = SimpleNamespace(image_processor=AutoImageProcessor.from_pretrained(args.tokenizer), video_processor=video_processor)

        reference = tiny_h3.Reference(os.path.join(args.out, "reference"))
        generator = torch.Generator().manual_seed(2339)
        parts = (transformer, text_encoder, vae, audio_vae, tokenizer, processor, te, vae_tool)
        cases = {name: run_case(name, case, parts, reference, generator) for name, case in CASES.items()}
    reference.save(dict(cases=cases, sample_rate=audio_vae.config.sampling_rate, hop=audio_vae.hop_length, condition_level=CONDITION_LEVEL))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
