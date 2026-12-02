"""CLAP fusion (laion/clap-htsat-fused) and larger_clap_* reference tensors (transformers ClapModel, CPU).

Fused model: a 29.4 s recording (librispeech-1272-128104-0004.wav at 48 kHz) goes through the fusion branch: the global view (the whole
mel resized to 1001 frames) and three 10 s crops. transformers draws the crop starts with numpy's RNG; the reference makes them
deterministic by taking the middle start of each third (np.random.choice -> the middle element), the rule Sharplight's host side uses.
Also the first 10 s of jfk.wav (clap_in.f32, written by reference_clap.py) as a short clip (four copies of the same mel, is_longer).

larger_clap_general / _music / _music_and_speech are unfused (enable_fusion unset): audio embedding of clap_in.f32, text embeddings and
zero-shot logits.
"""
import os, math
ROOT = os.path.expanduser("~/models/audio-models")
AUDIO = os.path.expanduser("~/models/audio")
REFS = ROOT + "/refs"
os.makedirs(REFS, exist_ok=True)
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import ClapModel, ClapProcessor
torch.set_num_threads(8)

np.random.choice = lambda r: r[len(r) // 2]  # deterministic crops: the middle start of each third

labels = ["a person speaking", "a dog barking", "music playing", "a car engine", "silence"]
short = np.fromfile(REFS + '/clap_in.f32', dtype='<f4')
a, sr = sf.read(AUDIO + '/librispeech-1272-128104-0004.wav', dtype='float32')
if a.ndim > 1:
    a = a.mean(1)
g = math.gcd(48000, sr)
long = resample_poly(a, 48000 // g, sr // g).astype('float32')
long.astype('<f4').tofile(REFS + '/clap_fused_in.f32')


def run(name, prefix, clips):
    m = ClapModel.from_pretrained(ROOT + '/' + name).eval()
    p = ClapProcessor.from_pretrained(ROOT + '/' + name)
    with torch.no_grad():
        te = []
        for l in labels:
            t = p(text=[l], return_tensors='pt', padding=True)
            r = m.get_text_features(**t)
            te.append((r.pooler_output if hasattr(r, 'pooler_output') else r)[0])
        te = torch.stack(te)
        te.numpy().astype('<f4').tofile(f'{REFS}/{prefix}_text_embed.f32')
        tn = te / te.norm(dim=-1, keepdim=True)
        for tag, x in clips:
            inputs = p(audio=x, sampling_rate=48000, return_tensors='pt')
            feats = inputs['input_features']
            print(name, tag, 'features', tuple(feats.shape), 'is_longer', inputs.get('is_longer'))
            feats[0].numpy().astype('<f4').tofile(f'{REFS}/{prefix}{tag}_features.f32')
            kwargs = {'is_longer': inputs['is_longer']} if 'is_longer' in inputs else {}
            ae = m.get_audio_features(input_features=feats, **kwargs)
            ae = ae.pooler_output if hasattr(ae, 'pooler_output') else ae
            an = ae / ae.norm(dim=-1, keepdim=True)
            logits = m.logit_scale_a.exp() * an @ tn.T
            print(logits.softmax(-1))
            ae[0].numpy().astype('<f4').tofile(f'{REFS}/{prefix}{tag}_audio_embed.f32')
            logits[0].numpy().astype('<f4').tofile(f'{REFS}/{prefix}{tag}_logits.f32')


run('clap-htsat-fused', 'clap_fused', [('', long), ('_short', short)])
for v in ['general', 'music', 'music_and_speech']:
    run('larger_clap_' + v, 'larger_clap_' + v, [('', short)])
