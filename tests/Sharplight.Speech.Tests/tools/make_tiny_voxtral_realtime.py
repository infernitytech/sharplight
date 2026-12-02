"""Writes a tiny random voxtral_realtime checkpoint (the live-transcription exactness tests, #1043).

Usage (venv with torch and transformers >= 5.23):
    python make_tiny_voxtral_realtime.py <Voxtral-Mini-4B-Realtime-2602 dir> <out dir>

Copies config.json (shrunk: 2 audio layers of width 64 with a 24-row sliding window, 2 text layers of width 64), tekken.json, processor_config.json and
generation_config.json from the real checkpoint and writes random weights (seed 1043) with an untied output head whose rows of the pad, word-marker and 64
ordinary word tokens are scaled up, so the greedy output is a mix of pads, word markers and words that depends on the audio (random rows would pick
arbitrary tokens, scaled tied rows make the decoder repeat its input token).
"""
import json
import os
import shutil
import sys

import torch
from transformers import VoxtralRealtimeConfig, VoxtralRealtimeForConditionalGeneration


# Word pieces of the real model's transcripts of jfk.wav and the LibriSpeech clip (tekken ids).
WORDS = [1033, 1044, 1045, 1046, 1115, 1258, 1261, 1265, 1278, 1294, 1307, 1317, 1321, 1359, 1394, 1408, 1435, 1455, 1475, 1513, 1514, 1522, 1584, 1605, 1627, 1636, 1653, 1681, 1710, 1794, 1878, 1894, 1925, 2015, 2036, 2143, 2252, 2372, 2434, 2479, 2549, 2595, 2879, 2928, 3039, 3060, 3066, 3315, 3986, 4058, 4237, 5186, 6168, 6816, 8223, 9034, 10133, 10177, 12078, 14771, 15463, 18147, 18276, 19436]

PAD_BIAS_INPUT = float(os.environ.get("TINY_BIAS_INPUT", 1.0))
PAD_BIAS = float(os.environ.get("TINY_PAD_BIAS", 3.0))
MARKER_BIAS = float(os.environ.get("TINY_MARKER_BIAS", 2.8))


def main(real: str, out: str) -> None:
    with open(os.path.join(real, "config.json")) as f:
        config = json.load(f)
    config["audio_config"].update(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=4, head_dim=16,
                                  num_hidden_layers=2, sliding_window=24)
    config["text_config"].update(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                 num_hidden_layers=2)
    config["hidden_size"] = 64
    config["text_config"]["tie_word_embeddings"] = False
    config["tie_word_embeddings"] = False
    config["dtype"] = "float32"
    torch.manual_seed(1043)
    model = VoxtralRealtimeForConditionalGeneration(VoxtralRealtimeConfig(**config)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.08)
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or "norm" in name.split(".")[-2]:
                p.fill_(1.0)
        head = model.get_output_embeddings().weight
        head.mul_(0.05)
        favoured = [32, 33] + WORDS
        head[favoured] *= 40.0
        # A shared component of every input embedding (dimension 0) carries through the residual stream; the pad and marker rows read it, so pads win
        # most steps and the audio's part of the hidden state decides when a marker or a word comes.
        model.get_input_embeddings().weight[:, 0] = PAD_BIAS_INPUT
        head[32, 0] = PAD_BIAS
        head[33, 0] = MARKER_BIAS
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    for name in ["tekken.json", "processor_config.json", "generation_config.json"]:
        shutil.copy(os.path.join(real, name), os.path.join(out, name))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
