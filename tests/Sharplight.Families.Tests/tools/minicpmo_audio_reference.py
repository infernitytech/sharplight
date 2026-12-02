"""MiniCPM-o (2.6 / 4.5) audio tower reference on openbmb's audio GGUF weights.

Mirrors openbmb's remote code (modeling_minicpmo.py get_audio_embedding with chunk_length = config.audio_chunk_length = 1.0,
processing_minicpmo.py process_audio_batch / get_audio_placeholder): Whisper log-mel features of the recording (30 s chunks, trimmed
to the real frames), Whisper encoder over the real frames with the 1-s block-causal chunk mask (subsequent_chunk_mask, 50 rows per
chunk, all left chunks; a recording longer than 30 s is one batch of 30-s windows zero-padded to 3000 frames whose keys are masked from
the window's mel frame count on, as get_audio_embedding's padding_mask does), final LayerNorm, projector linear1 -> ReLU -> linear2, AvgPool1d(pool_step) over rows.

usage: python minicpmo_audio_reference.py <audio.gguf> <recording.wav> <out-dir> [--full-attention]
writes <out-dir>/<name>.mel.f32 ([frames, 80] row-major), <name>.audio.f32 ([rows, hidden]) and <name>.json (shapes, placeholder layout).
"""
import json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import gguf
import soundfile as sf
from transformers import WhisperFeatureExtractor

gguf_path, wav_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
full_attention = "--full-attention" in sys.argv
torch.set_grad_enabled(False)

r = gguf.GGUFReader(gguf_path)
def kv(name):
    f = r.fields[name]
    return f.parts[f.data[0]].tolist()[0] if len(f.data) == 1 else [f.parts[i].tolist()[0] for i in f.data]
W = {}
for t in r.tensors:
    a = np.array(t.data).astype(np.float32)
    W[t.name] = torch.from_numpy(a.reshape([int(x) for x in reversed(t.shape.tolist())]) if a.ndim == 1 and len(t.shape) > 1 else a)
heads = kv("encoder_attention_heads"); layers = kv("encoder_layers"); d = kv("d_model"); pool = kv("audio_pool_step")

wav, sr = sf.read(wav_path, dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=1)
assert sr == 16000, f"resample {wav_path} to 16 kHz first ({sr})"

fe = WhisperFeatureExtractor(feature_size=80)
chunks = [wav[i:i + 480000] for i in range(0, len(wav), 480000)] or [wav]
mels = []
for c in chunks:
    o = fe(c, sampling_rate=16000, return_tensors="pt", padding="max_length", return_attention_mask=True)
    n = int(o["attention_mask"].sum())
    mels.append(o["input_features"][0, :, :n])

batched = len(mels) > 1
def encoder(mel):  # mel [80, T]
    n = mel.shape[1]
    if batched:  # the remote code pads every window to the longest (3000 frames) with zeros and masks keys from the mel frame count on
        mel = F.pad(mel, (0, 3000 - n))
    x = F.gelu(F.conv1d(mel[None], W["encoder.conv1.weight"], W["encoder.conv1.bias"].reshape(-1), padding=1))
    x = F.gelu(F.conv1d(x, W["encoder.conv2.weight"], W["encoder.conv2.bias"].reshape(-1), stride=2, padding=1))
    x = x[0].T  # [rows, d]
    rows = x.shape[0]
    x = x + W["encoder.positional_embedding"][:rows]
    mask = torch.zeros(rows, rows)
    if not full_attention:
        chunk = 50
        idx = torch.arange(rows)
        allowed = idx[None, :] < ((idx[:, None] // chunk + 1) * chunk)
        if batched:
            allowed &= idx[None, :] < n
        mask[~allowed] = float("-inf")
    hd = d // heads
    for i in range(layers):
        p = f"encoder.blocks.{i}."
        h = F.layer_norm(x, (d,), W[p + "attn_ln.weight"], W[p + "attn_ln.bias"], 1e-5)
        q = (h @ W[p + "attn.query.weight"].T + W[p + "attn.query.bias"]).view(rows, heads, hd).transpose(0, 1)
        k = (h @ W[p + "attn.key.weight"].T).view(rows, heads, hd).transpose(0, 1)
        v = (h @ W[p + "attn.value.weight"].T + W[p + "attn.value.bias"]).view(rows, heads, hd).transpose(0, 1)
        a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(hd) + mask, dim=-1) @ v
        x = x + a.transpose(0, 1).reshape(rows, d) @ W[p + "attn.out.weight"].T + W[p + "attn.out.bias"]
        h = F.layer_norm(x, (d,), W[p + "mlp_ln.weight"], W[p + "mlp_ln.bias"], 1e-5)
        x = x + F.gelu(h @ W[p + "mlp.0.weight"].T + W[p + "mlp.0.bias"]) @ W[p + "mlp.2.weight"].T + W[p + "mlp.2.bias"]
    x = F.layer_norm(x, (d,), W["encoder.ln_post.weight"], W["encoder.ln_post.bias"], 1e-5)
    x = torch.relu(x @ W["audio_projector.linear1.weight"].T + W["audio_projector.linear1.bias"])
    x = x @ W["audio_projector.linear2.weight"].T + W["audio_projector.linear2.bias"]
    x = F.avg_pool1d(x.T[None], pool, pool)[0].T
    return x[:((n - 1) // 2 + 1 - pool) // pool + 1]

outs = [encoder(m) for m in mels]
emb = torch.cat(outs)
name = os.path.splitext(os.path.basename(wav_path))[0]
os.makedirs(out_dir, exist_ok=True)
torch.cat(mels, dim=1).T.contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, name + ".mel.f32"))
emb.numpy().astype("<f4").tofile(os.path.join(out_dir, name + ".audio.f32"))
# the processor's placeholder: per recording <|audio_start|> + <unk> * n + <|audio_end|> for every 1-s chunk (n = embeds per chunk)
cnn_chunk = (100 - 1) // 2 + 1
per_chunk = (cnn_chunk - pool) // pool + 1
feature_lens = math.ceil(len(wav) / 160)
total = ((feature_lens - 1) // 2 + 1 - pool) // pool + 1
groups = [min(per_chunk, total - i) for i in range(0, total, per_chunk)]
json.dump({"samples": len(wav), "mel_frames": [int(m.shape[1]) for m in mels], "rows": int(emb.shape[0]), "hidden": int(emb.shape[1]),
           "pool_step": pool, "full_attention": full_attention, "placeholder_groups": groups},
          open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
print(name, "mel", [tuple(m.shape) for m in mels], "emb", tuple(emb.shape), "groups", len(groups), "rows(placeholder)", sum(groups))
