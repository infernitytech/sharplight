#!/usr/bin/env python3
"""Gemma 4 audio embeddings from transformers for Gemma4HfAudioTests (#2154).

Runs the checkpoint's own feature extractor on a 16 kHz mono WAV and the audio tower with its projection in float32 (the checkpoint's bf16
weights upcast): gemma4 checkpoints (E2B / E4B) through Gemma4AudioModel + Gemma4MultimodalEmbedder (log-mel features, the conformer),
gemma4_unified ones (12B) through Gemma4UnifiedMultimodalEmbedder (raw waveform frames). Only the tower's tensors are read, so the language
model is never built.

    gemma4_hf_audio_reference.py <checkpoint dir> <audio.wav> <out prefix>

Writes <out prefix>.bin (int32 rows, int32 width, rows x width float32: the valid rows the language model receives) and <out prefix>.json
(rows, width, the transformers version).
"""
import json
import struct
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoFeatureExtractor, __version__


def tower_tensors(directory: Path, prefixes):
    tensors = {}
    for f in sorted(directory.glob("*.safetensors")):
        with safe_open(str(f), "pt") as st:
            for k in st.keys():
                if any(k.startswith(p) for p in prefixes):
                    tensors[k] = st.get_tensor(k).float()
    return tensors


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, "16-bit mono expected"
        rate = w.getframerate()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return samples, rate


def main():
    directory, wav, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    config = AutoConfig.from_pretrained(directory)
    extractor = AutoFeatureExtractor.from_pretrained(directory)
    samples, rate = read_wav(wav)
    batch = extractor([samples], sampling_rate=rate, return_tensors="pt")
    features = batch["input_features"].float()
    mask = batch.get("input_features_mask")
    with torch.no_grad():
        if config.model_type == "gemma4_unified":
            from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedMultimodalEmbedder

            embedder = Gemma4UnifiedMultimodalEmbedder(config.audio_config, config.text_config).float().eval()
            tensors = tower_tensors(directory, ["model.embed_audio."])
            embedder.load_state_dict({"embedding_projection.weight": tensors["model.embed_audio.embedding_projection.weight"]}, strict=False)
            rows = embedder(features)
            valid = mask if mask is not None else torch.ones(rows.shape[:2], dtype=torch.bool)
        else:
            from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel, Gemma4MultimodalEmbedder

            config.audio_config._attn_implementation = "eager"
            tower = Gemma4AudioModel(config.audio_config).float().eval()
            embedder = Gemma4MultimodalEmbedder(config.audio_config, config.text_config).float().eval()
            tensors = tower_tensors(directory, ["model.audio_tower.", "model.embed_audio."])
            tower_state = {k[len("model.audio_tower."):]: v for k, v in tensors.items() if k.startswith("model.audio_tower.")}
            missing, unexpected = tower.load_state_dict(tower_state, strict=False)
            assert not unexpected and not [m for m in missing if "inv_freq" not in m and "rel_pos_enc" not in m], (missing, unexpected)
            missing, unexpected = embedder.load_state_dict({"embedding_projection.weight": tensors["model.embed_audio.embedding_projection.weight"]}, strict=False)
            assert not unexpected and all("embedding_pre_projection_norm" in m for m in missing), (missing, unexpected)
            output = tower(features, mask.bool() if mask is not None else None)
            rows = embedder(output.last_hidden_state)
            valid = output.attention_mask
        rows = rows[valid.bool()] if valid is not None else rows.reshape(-1, rows.shape[-1])
    rows = rows.reshape(-1, rows.shape[-1]).float().contiguous()
    with open(out + ".bin", "wb") as f:
        f.write(struct.pack("<ii", rows.shape[0], rows.shape[1]))
        f.write(rows.numpy().astype("<f4").tobytes())
    meta = {"samples": int(samples.shape[0]), "rows": rows.shape[0], "dim": rows.shape[1], "transformers": __version__}
    Path(out + ".json").write_text(json.dumps(meta) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
