"""A tiny random Kyutai TTS (kyutai/tts-1.6b-en_fr's layout, or another release's: the layout follows the config.json given) for the .slm round trip and the
parity cases of MoshiTtsTests.

The LM has the release's streams (text + 32 Mimi codebooks, delays [0, 0, 2 x 31]), vocabularies, conditioners (speaker_wavs tensor of width 512 by
cross-attention with sinusoidal positions, cfg and control LUTs summed into the input), second text stream (demuxed text embeddings) and depformer
(32 steps on the release's 11-set weight schedule, low-rank codebook embeddings) at small widths; the attention context is short (24 frames) so that the
sliding window shows within a short utterance. The Mimi codec and the text tokenizer are copied (the STT release's Mimi is the same checkpoint,
e351c8d8 epoch 125). Also writes a random voice embedding (`voices/tiny.safetensors`, the layout of kyutai/tts-voices: speaker_wavs [1, 512, frames]).

Variants (#1042): kyutai/tts-0.75b-en-public's config.json gives its layout (no conditioners, no cross-attention: voices are audio prefixes; 16 codebooks,
a 5-entry text head, real classifier-free guidance); `--drop-condition cfg` removes the distilled CFG condition from a conditioned release's config (a
voice-embedding model with real CFG, as no release has it). Neither writes a voice embedding when the config has no `speaker_wavs` condition.

Usage (Mac mini; see tests/Sharplight.TextToSpeech.Tests/tools/make_moshi_tts_reference.py for the environment):
  NO_TORCH_COMPILE=1 PYTHONPATH=~/venvs/moshi-pkgs ~/venvs/diffusers/bin/python tools/make-tiny-moshi-tts.py \
      ~/models/s2s/tts-1.6b-en_fr/config.json ~/models/s2s/stt-1b-en_fr/mimi-pytorch-e351c8d8@125.safetensors \
      ~/models/s2s/tts-1.6b-en_fr/tokenizer_spm_8k_en_fr_audio.model ~/models/s2s/tiny-moshi-tts
  ... tools/make-tiny-moshi-tts.py ~/models/s2s/tts-0.75b-en-public/config.json \
      ~/models/s2s/tts-0.75b-en-public/tokenizer-e351c8d8-checkpoint125.safetensors \
      ~/models/s2s/tts-0.75b-en-public/tokenizer_spm_8k_en_fr_audio.model ~/models/s2s/tiny-moshi-tts-public
  ... tools/make-tiny-moshi-tts.py ~/models/s2s/tiny-moshi-tts/config.json <mimi> <tokenizer> ~/models/s2s/tiny-moshi-tts-nocfg --drop-condition cfg
"""

import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

TINY = {
    "dim": 256,
    "num_heads": 2,
    "num_layers": 2,
    "hidden_scale": 4.125,
    "context": 24,
    "depformer_dim": 128,
    "depformer_dim_feedforward": 192,
    "depformer_num_heads": 2,
    "depformer_num_layers": 2,
    "depformer_low_rank_embeddings": 32,
}

LM_ONLY = ("moshi_name", "mimi_name", "tokenizer_name", "lora_name", "mimi_config_name", "model_type", "lm_gen_config", "tts_config", "stt_config", "model_id")


def release_layout(state):
    """The released checkpoints' names: the per-step attention projections fused (in_projs.{i}.weight -> in_proj_weight, out_projs.{i}.weight -> out_proj.weight)."""
    out = {}
    fused = {}
    for k, v in state.items():
        for split, name in ((".in_projs.", ".in_proj_weight"), (".out_projs.", ".out_proj.weight")):
            if split in k:
                stem, rest = k.split(split)
                fused.setdefault(stem + name, []).append((int(rest.split(".")[0]), v))
                break
        else:
            out[k] = v
    for k, parts in fused.items():
        out[k] = torch.cat([v for _, v in sorted(parts, key=lambda p: p[0])], dim=0)
    return out


def main():
    config_path, mimi, tokenizer, out = sys.argv[1:5]
    dropped = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--drop-condition"]
    from moshi.models import loaders

    raw = json.loads(open(config_path).read())
    raw = raw | TINY
    for name in dropped:
        del raw["conditioners"][name]
        for kind in ("sum", "cross", "prepend"):
            raw["fuser"][kind] = [c for c in raw["fuser"].get(kind, []) if c != name]
    if "control" in raw["conditioners"]:
        raw["conditioners"]["control"]["lut"]["dim"] = 64
    raw["moshi_name"] = "model.safetensors"
    raw["mimi_name"] = "tokenizer-e351c8d8-checkpoint125.safetensors"
    raw["tokenizer_name"] = os.path.basename(tokenizer)
    lm_kwargs = {k: v for k, v in raw.items() if k not in LM_ONLY}

    os.makedirs(out, exist_ok=True)
    torch.manual_seed(1234)
    lm = loaders.get_moshi_lm(None, lm_kwargs=json.loads(json.dumps(lm_kwargs)), device="cpu", dtype=torch.float32)
    with torch.no_grad():
        # The package leaves the attention projections and the depformer at PyTorch's defaults; give every tensor a visible scale.
        for name, p in lm.named_parameters():
            if name.endswith("alpha"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif name.endswith("norm_cross.weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif name.endswith("norm_cross.bias") or name.endswith("learnt_padding"):
                p.copy_(0.1 * torch.randn_like(p))
            elif p.dim() >= 2:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    state = release_layout(lm.state_dict())
    # As released: the LM in bfloat16, the conditioners in float32.
    state = {k: (v if k.startswith("condition_provider.") else v.to(torch.bfloat16)).contiguous() for k, v in state.items()}
    save_file(state, os.path.join(out, raw["moshi_name"]))
    shutil.copyfile(mimi, os.path.join(out, raw["mimi_name"]))
    shutil.copyfile(tokenizer, os.path.join(out, raw["tokenizer_name"]))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(raw, f, indent=1)
    if "speaker_wavs" not in raw["conditioners"]:
        print("wrote", out, sum(v.numel() for v in state.values()), "parameters")
        return
    voice = torch.randn(1, 512, 20)
    os.makedirs(os.path.join(out, "voices"), exist_ok=True)
    save_file({"speaker_wavs": voice.contiguous()}, os.path.join(out, "voices", "tiny.safetensors"), metadata={"sig": raw["model_id"]["sig"], "epoch": str(raw["model_id"]["epoch"])})
    print("wrote", out, sum(v.numel() for v in state.values()), "parameters")


if __name__ == "__main__":
    main()
