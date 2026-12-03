# #1328 timing aid only: copies a Gemma 4 E2B/E4B clip GGUF into one Sharplight loads (its text steps never run the projector):
# drops the audio half (a.*, mm.a.*, clip.audio.*), the per-linear clamp tensors (*.input_min/max, *.output_min/max) and adds identity
# v.std_bias / v.std_scale. Images through this file are NOT the model's (clamps missing) — see the follow-up issue in §391.
import sys, gguf
src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
w = gguf.GGUFWriter(dst, arch=r.fields['general.architecture'].contents())
for k, f in r.fields.items():
    if k.startswith('GGUF.') or k == 'general.architecture' or k.startswith('clip.audio.'):
        continue
    v = f.contents()
    if k == 'clip.has_audio_encoder':
        v = False
    vt = f.types[0]
    if vt == gguf.GGUFValueType.ARRAY:
        w.add_key_value(k, v, vt, sub_type=f.types[-1])
    else:
        w.add_key_value(k, v, vt)
import re
clamp = re.compile(r'\.(input|output)_(min|max)$')
kept = [t for t in r.tensors if not (t.name.startswith('a.') or t.name.startswith('mm.a.') or clamp.search(t.name))]
print('dropped', len(r.tensors) - len(kept), [t.name for t in r.tensors if t.name.startswith('mm')])
for t in kept:
    w.add_tensor(t.name, t.data, raw_shape=list(reversed([int(x) for x in t.shape])) if False else None, raw_dtype=t.tensor_type)
import numpy as np
names = {t.name for t in r.tensors}
if 'v.std_bias' not in names:  # E2B / E4B have no standardization: identity (timing only, see §391)
    width = int(r.fields['clip.vision.embedding_length'].contents())
    w.add_tensor('v.std_bias', np.zeros(width, np.float32)); w.add_tensor('v.std_scale', np.ones(width, np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
