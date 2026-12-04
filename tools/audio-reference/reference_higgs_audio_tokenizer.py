"""Reference tensors of the Higgs Audio v2 tokenizer (OmniVoice's audio_tokenizer folder) with transformers' HiggsAudioV2TokenizerModel.

Inputs: mimi_in.f32 (jfk, 24 kHz mono). Writes higgs_codes.i32 ([8, T] codes at the highest bandwidth, row-major), higgs_dec.f32 (decode of those codes),
higgs_semantic.f32 (the HuBERT features averaged over layers, [T', 768], before the semantic encoder) and, for the quantizer's near-ties (#1559),
higgs_codes_alt.i32 ([8, T] the runner-up codebook entry of each code) and higgs_codes_gap.f32 ([8, T] its relative squared-distance gap
(d_runner_up - d_best) / d_best, in float64 from the quantizer stage's own input).
Usage: python reference_higgs_audio_tokenizer.py <audio_tokenizer dir>   (needs torchaudio for the 24 -> 16 kHz resampling)
"""
import os, sys, numpy as np, torch
from transformers import HiggsAudioV2TokenizerModel

torch.set_num_threads(4)
refs = os.path.expanduser("~/models/audio-models/refs")
model = HiggsAudioV2TokenizerModel.from_pretrained(sys.argv[1], dtype=torch.float32).eval()
x = torch.from_numpy(np.fromfile(refs + "/mimi_in.f32", dtype="<f4"))[None, None, :]
stage_inputs = {}
for i, q in enumerate(model.quantizer.quantizers):
    q.project_in.register_forward_hook(lambda mod, inp, out, i=i: stage_inputs.setdefault(i, out.detach().clone()))
with torch.no_grad():
    semantic = model._extract_semantic_features(x)[0]
    print("semantic", semantic.shape)
    semantic.numpy().astype("<f4").tofile(refs + "/higgs_semantic.f32")
    stage_inputs.clear()
    codes = model.encode(x, return_dict=False)  # [1, 8, T]
    print("codes", codes.shape)
    codes[0].contiguous().numpy().astype("<i4").tofile(refs + "/higgs_codes.i32")
    alt, gap = [], []
    for i in range(codes.shape[1]):
        d = torch.cdist(stage_inputs[i][0].double(), model.quantizer.quantizers[i].codebook.embed.double()) ** 2  # [T, codebook_size]
        top = torch.topk(d, 2, dim=1, largest=False)
        assert torch.equal(top.indices[:, 0], codes[0, i]), f"stage {i}: float64 argmin differs from the float32 codes"
        alt.append(top.indices[:, 1])
        gap.append((top.values[:, 1] - top.values[:, 0]) / top.values[:, 0])
    torch.stack(alt).numpy().astype("<i4").tofile(refs + "/higgs_codes_alt.i32")
    gap = torch.stack(gap)
    gap.numpy().astype("<f4").tofile(refs + "/higgs_codes_gap.f32")
    print("smallest relative gaps", torch.sort(gap.flatten()).values[:4].tolist())
    wav = model.decode(codes, return_dict=False)
    print("wav", wav.shape, float(wav.abs().max()))
    wav[0, 0].numpy().astype("<f4").tofile(refs + "/higgs_dec.f32")
