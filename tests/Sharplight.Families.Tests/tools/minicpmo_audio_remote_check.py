"""Runs openbmb's own MiniCPM-o audio code (MiniCPMWhisperEncoder, MultiModalProjector, get_audio_embedding, process_audio_batch with
MiniCPMAAudioProcessor) on the audio GGUF's weights, or on a checkpoint folder's apm.* / audio_projection_layer.* safetensors (MiniCPM-o 2.6, #780),
and compares with minicpmo_audio_reference.py's output.
usage: python minicpmo_audio_remote_check.py <remote-code-dir> <audio.gguf | hf-dir> <recording-16k.wav> <reference-dir>"""
import json, math, os, sys, types, re
import numpy as np, torch, soundfile as sf
from torch import nn
code, gguf_path, wav_path, ref_dir = sys.argv[1:5]
torch.set_grad_enabled(False)
src = open(os.path.join(code, "modeling_minicpmo.py")).read().split("\n")
proc = open(os.path.join(code, "processing_minicpmo.py")).read().split("\n")
def block(lines, start_pat):
    i = next(k for k, l in enumerate(lines) if re.match(start_pat, l))
    j = i + 1
    indent = len(lines[i]) - len(lines[i].lstrip())
    while j < len(lines) and (lines[j].strip() == "" or lines[j].lstrip().startswith(")") or len(lines[j]) - len(lines[j].lstrip()) > indent):
        j += 1
    import textwrap
    return textwrap.dedent("\n".join(lines[i:j]))
from typing import Optional, Tuple, Union, List, Dict, Any
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from transformers.activations import ACT2FN
from transformers.cache_utils import EncoderDecoderCache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor
from transformers.audio_utils import spectrogram, window_function
import copy
try:  # 2.6's encoder layer picks its attention from this table (transformers 4.x)
    from transformers.models.whisper.modeling_whisper import WHISPER_ATTENTION_CLASSES
except ImportError:
    pass
g = dict(globals())
for pat in [r"^class MiniCPMWhisperEncoderLayer", r"^class MiniCPMWhisperEncoder\(", r"^class MultiModalProjector"]:
    exec(block(src, pat), g)
# 4.5's processing module has process_audio_batch + MiniCPMAAudioProcessor; 2.6's MiniCPMOProcessor.audio_feature_extract (WhisperFeatureExtractor).
v26 = not any(re.match(r"^def process_audio_batch", l) for l in proc)
if v26:
    proc_ns = {}
    exec(block(proc, r"^    def audio_feature_extract\(").replace("@staticmethod", ""), g, proc_ns)
else:
    for pat in [r"^def chunk_audio", r"^def process_audio_batch", r"^class MiniCPMAAudioProcessor"]:
        exec(block(proc, pat), g)
model_ns = {}
for pat in [r"^    def subsequent_chunk_mask", r"^    def _get_feat_extract_output_lengths", r"^    def get_audio_embedding\("]:
    exec(block(src, pat).replace("@staticmethod", ""), g, model_ns)
cfg = json.load(open(os.path.join(code, "config.json")))
ac = WhisperConfig(**cfg["audio_config"]); ac._attn_implementation = "eager"
apm = g["MiniCPMWhisperEncoder"](ac).eval()
if os.path.isdir(gguf_path):
    import glob
    from safetensors.torch import safe_open
    H = {}
    for path in sorted(glob.glob(os.path.join(gguf_path, "*.safetensors"))):
        with safe_open(path, "pt") as f:
            H.update({k: f.get_tensor(k).float() for k in f.keys() if k.startswith(("apm.", "audio_projection_layer."))})
    apm.load_state_dict({k[4:]: v for k, v in H.items() if k.startswith("apm.")}, strict=True)
    W = {"audio_projector." + k[len("audio_projection_layer."):]: v for k, v in H.items() if k.startswith("audio_projection_layer.")}
else:
    import gguf
    r = gguf.GGUFReader(gguf_path)
    W = {t.name: torch.from_numpy(np.array(t.data).astype(np.float32)) for t in r.tensors}
def hf(n):
    n = n.replace("encoder.", "", 1).replace("blocks.", "layers.").replace("attn.query", "self_attn.q_proj").replace("attn.key", "self_attn.k_proj")
    n = n.replace("attn.value", "self_attn.v_proj").replace("attn.out", "self_attn.out_proj").replace("attn_ln", "self_attn_layer_norm")
    n = n.replace("mlp_ln", "final_layer_norm").replace("mlp.0", "fc1").replace("mlp.2", "fc2").replace("ln_post", "layer_norm")
    return n.replace("positional_embedding", "embed_positions.weight")
if not os.path.isdir(gguf_path):
    sd = apm.state_dict(); loaded = set()
    for k, v in W.items():
        if k.startswith("audio_projector"): continue
        name = hf(k)
        assert name in sd, (k, name)
        sd[name].copy_(v.reshape(sd[name].shape)); loaded.add(name)
    assert loaded == set(sd.keys()) - {k for k in sd if k.endswith("k_proj.bias")}, set(sd.keys()) - loaded
proj = g["MultiModalProjector"](in_dim=ac.d_model, out_dim=W["audio_projector.linear2.weight"].shape[0]).eval()
for k in ["linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"]:
    getattr(proj, k.split(".")[0]).__getattr__(k.split(".")[1]).data.copy_(W["audio_projector." + k].reshape(getattr(proj, k.split(".")[0]).__getattr__(k.split(".")[1]).shape))
self = types.SimpleNamespace(apm=apm, audio_projection_layer=proj, audio_avg_pooler=nn.AvgPool1d(cfg["audio_pool_step"], cfg["audio_pool_step"]),
                             audio_encoder_layer=-1, config=types.SimpleNamespace(audio_pool_step=cfg["audio_pool_step"]), training=False)
import inspect  # a static method in 4.5, an instance method in 2.6
mask_fn = model_ns["subsequent_chunk_mask"]
self.subsequent_chunk_mask = types.MethodType(mask_fn, self) if next(iter(inspect.signature(mask_fn).parameters)) == "self" else mask_fn
self._get_feat_extract_output_lengths = types.MethodType(model_ns["_get_feat_extract_output_lengths"], self)
wav, sr = sf.read(wav_path, dtype="float32"); assert sr == 16000
if v26:
    stub = types.SimpleNamespace(feature_extractor=WhisperFeatureExtractor(feature_size=80), get_audio_placeholder=lambda *a: "")
    feats, lens, _ = proc_ns["audio_feature_extract"](stub, [wav], None, True, 16000)
else:
    fe = g["MiniCPMAAudioProcessor"](feature_size=80, sampling_rate=16000, padding_value=0.0, return_attention_mask=True)
    feats, lens = g["process_audio_batch"]([wav], fe, 16000, 30, True)
embeds = model_ns["get_audio_embedding"](self, {"audio_features": feats, "audio_feature_lens": lens}, chunk_length=cfg["audio_chunk_length"])
remote = torch.cat(embeds[0]).float().numpy()
name = os.path.splitext(os.path.basename(wav_path))[0]
ref = np.fromfile(os.path.join(ref_dir, name + ".audio.f32"), dtype="<f4").reshape(remote.shape)
mel_ref = np.fromfile(os.path.join(ref_dir, name + ".mel.f32"), dtype="<f4")
mel_remote = torch.cat([feats[i, :, :int(l)] for i, l in enumerate(lens[0])], dim=1).T.contiguous().numpy().reshape(-1)
print(name, "rows", remote.shape, "mel max|d|", float(np.abs(mel_ref - mel_remote).max()), "emb max|d|", float(np.abs(ref - remote).max()), "max|ref|", float(np.abs(ref).max()))
d = np.abs(ref - remote).max(axis=1)
print("rows with max|d| > 1e-3:", [int(i) for i in np.nonzero(d > 1e-3)[0]][:40], "worst row", int(d.argmax()))
