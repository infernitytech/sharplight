"""Reference tensors for a MiniCPM-o 4.5 token2wav voice taken from a recording (Step-Audio2's Token2wav._prepare_prompt + flow.setup_cache), float32 on the CPU.

Usage:
    TORCHDYNAMO_DISABLE=1 python -I make_minicpmo_token2wav_voice_reference.py <minicpmo_utils src> <torchaudio src> <MiniCPM-o-4_5 folder> <prompt.wav> <out>

<minicpmo_utils src> is the src/ folder of the minicpmo-utils 1.0.7 sdist (`pip download --no-deps --no-binary :all: minicpmo-utils==1.0.7`).
<torchaudio src> is a folder holding torchaudio's pure-Python torchaudio/compliance/kaldi.py and torchaudio/functional/functional.py (unzipped from any
torchaudio wheel, e.g. 2.11.1): kaldi.fbank and the sinc resampler are loaded from there, because no torchaudio build matches every torch.
The MiniCPM-o-4_5 folder holds openbmb/MiniCPM-o-4_5's assets/token2wav/ as token2wav/ (flow.pt, speech_tokenizer_v2_25hz.onnx, campplus.onnx) and
the #781 references in token2wav-ref/ (tokens.bin: the speech tokens decoded after the new voice). Needs torch, numpy, onnx, onnxruntime, einops and librosa.

The prompt (16 kHz mono PCM16) goes through _prepare_prompt: S3 tokenizer v2 tokens, CAM++ x-vector of the mean-subtracted Kaldi filter bank, the
24 kHz Matcha mel (fmax 8 kHz) of the recording resampled with torchaudio's sinc resampler, replicate-padded or cut to 2 frames per token. Then
flow.setup_cache(tokens + their first three as lookahead, mel, x-vector, n_timesteps=5) with seeded noise in place of the unseeded rand_noise buffer,
and the #781 tokens decoded as one last chunk after the new cache (inference_chunk(last_chunk=True)). Writes, time-major little-endian:
- prompt_tokens.bin (i32 [P]); xvector.bin (f32 [192]); prompt_mel.bin (f32 [2P, 80]); prompt_noise.bin (f32 [2P, 80]);
- prompt_mu.bin (f32 [2P, 80]): encoder_proj's output over the prompt; prompt_feat.bin (f32 [2P, 80]): the prompt pass's mel;
- conformer_cnn.bin [6, 512], conformer_kv.bin [10, 8, 2P, 128], estimator_cnn.bin [2, steps · 16, 2, 1024], estimator_kv.bin [2, steps · 16 · 8, 2P, 128]:
  the cache in prompt_cache.gguf's layout (docs/model-support.md 12.5);
- decode_noise.bin (f32 [2N, 80]) and decode_mel.bin (f32 [2N, 80]): the #781 tokens' noise and mel after the voice; voice.json (counts).
"""
import importlib.util
import json
import re
import os
import sys
import types
import wave

import numpy as np
import torch

STEPS = 5
DEPTH = 16


def save(out, name, array, dtype):
    np.ascontiguousarray(array, dtype=dtype).tofile(os.path.join(out, name + ".bin"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stub_packages(src, torchaudio_src):
    package = types.ModuleType("stepaudio2")
    package.__path__ = [os.path.join(src, "stepaudio2")]
    sys.modules["stepaudio2"] = package
    sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))
    sys.path.insert(0, src)
    kaldi = load_module("t2w_kaldi", os.path.join(torchaudio_src, "torchaudio", "compliance", "kaldi.py"))
    # torchaudio.functional.resample and its two helpers, without torchaudio's native extension.
    source = open(os.path.join(torchaudio_src, "torchaudio", "functional", "functional.py")).read()
    start = source.index("def _get_sinc_resample_kernel(")
    body = source.index("\n", source.index("def resample("))
    end = re.search(r"\n(?=[^\s#)])", source[body:]).start() + body
    namespace = {"torch": torch, "math": __import__("math"), "Optional": __import__("typing").Optional, "Tensor": torch.Tensor, "_CPU": torch.device("cpu")}
    exec(source[start:end], namespace)
    return kaldi, namespace["resample"]


def read_wav(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono PCM16 expected"
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def main(src, torchaudio_src, folder, recording, out):
    kaldi, resample = stub_packages(src, torchaudio_src)
    import onnxruntime
    import s3tokenizer.utils as s3utils
    from s3tokenizer.model_v2 import S3TokenizerV2
    from stepaudio2.cosyvoice2.flow.decoder_dit import DiT
    from stepaudio2.cosyvoice2.flow.flow import CausalMaskedDiffWithXvec
    from stepaudio2.cosyvoice2.flow.flow_matching import CausalConditionalCFM
    from stepaudio2.cosyvoice2.transformer.upsample_encoder_v2 import UpsampleConformerEncoderV2
    from stepaudio2.flashcosyvoice.utils.audio import mel_spectrogram

    os.makedirs(out, exist_ok=True)
    assets = os.path.join(folder, "token2wav")
    audio = torch.from_numpy(read_wav(recording))

    # Token2wav._prepare_prompt.
    tokenizer = S3TokenizerV2("speech_tokenizer_v2_25hz")
    tokenizer.init_from_onnx(os.path.join(assets, "speech_tokenizer_v2_25hz.onnx"))
    tokenizer.eval()
    mels, mels_lens = s3utils.padding([s3utils.log_mel_spectrogram(audio)])
    with torch.no_grad():
        codes, code_lens = tokenizer.quantize(mels, mels_lens)
    prompt_tokens = codes[:, :code_lens[0]].to(torch.int64)

    spk_feat = kaldi.fbank(audio.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
    spk_feat = spk_feat - spk_feat.mean(dim=0, keepdim=True)
    session = onnxruntime.InferenceSession(os.path.join(assets, "campplus.onnx"), providers=["CPUExecutionProvider"])
    xvector = torch.tensor(session.run(None, {session.get_inputs()[0].name: spk_feat.unsqueeze(0).numpy()})[0])

    audio24 = resample(audio.unsqueeze(0), 16000, 24000)
    prompt_mel = mel_spectrogram(audio24).transpose(1, 2)                                       # (1, T, 80)
    up = 2
    prompt_mel = torch.nn.functional.pad(prompt_mel, (0, 0, 0, prompt_tokens.shape[1] * up - prompt_mel.shape[1]), mode="replicate")

    encoder = UpsampleConformerEncoderV2(input_size=512, output_size=512, input_layer="linear", pre_lookahead_len=3, num_blocks=6, num_up_blocks=4,
                                         up_stride=2, up_scale_factor=2, attention_heads=8, pos_enc_layer_type="rel_pos_espnet",
                                         selfattention_layer_type="rel_selfattn", key_bias=True, linear_units=2048, normalize_before=True)
    estimator = DiT(in_channels=320, out_channels=80, mlp_ratio=4.0, depth=DEPTH, num_heads=8, head_dim=64, hidden_size=512)
    flow = CausalMaskedDiffWithXvec(input_size=512, output_size=80, spk_embed_dim=192, output_type="mel", vocab_size=6561, encoder=encoder,
                                    decoder=CausalConditionalCFM(estimator, inference_cfg_rate=0.7))
    flow.load_state_dict(torch.load(os.path.join(assets, "flow.pt"), map_location="cpu", weights_only=True), strict=True)
    flow.eval()

    decode_tokens = torch.from_numpy(np.fromfile(os.path.join(folder, "token2wav-ref", "tokens.bin"), dtype="<i4").astype(np.int64))
    prompt_frames = up * prompt_tokens.shape[1]
    frames = up * decode_tokens.shape[0]
    generator = torch.Generator().manual_seed(994)
    prompt_noise = torch.randn(1, 80, prompt_frames, generator=generator)
    decode_noise = torch.randn(1, 80, frames, generator=generator)
    decoder = flow.decoder
    decoder.rand_noise = torch.cat([prompt_noise, decode_noise], dim=2)
    decoder.cnn_cache_buffer = torch.zeros(STEPS, DEPTH, 2, 1024, 2)
    decoder.att_cache_buffer = torch.zeros(STEPS, DEPTH, 2, 8, prompt_frames + frames, 128)
    estimator.att_cache_buffer = torch.zeros(DEPTH, 2, 8, prompt_frames + frames, 128)

    captured = []
    flow.encoder_proj.register_forward_hook(lambda m, i, o: captured.append(o.detach().clone()))
    with torch.no_grad():
        lookahead = torch.cat([prompt_tokens, prompt_tokens[:, :3]], dim=1)
        # setup_cache's own steps, keeping the prompt pass's mel (setup_cache drops it).
        spk = flow.spk_embed_affine_layer(torch.nn.functional.normalize(xvector, dim=1))
        h, conformer_cnn, conformer_att = flow.encoder.forward_chunk(xs=flow.input_embedding(lookahead), last_chunk=False, cnn_cache=None, att_cache=None)
        h = flow.encoder_proj(h)
        feat, est_cnn, est_att = flow.decoder.forward_chunk(mu=h.transpose(1, 2).contiguous(), spks=spk, cond=prompt_mel.transpose(1, 2).contiguous(),
                                                            n_timesteps=STEPS, temperature=1.0, cnn_cache=None, att_cache=None)
        cache = {"conformer_cnn_cache": conformer_cnn.clone(), "conformer_att_cache": conformer_att.clone(),
                 "estimator_cnn_cache": est_cnn.clone(), "estimator_att_cache": est_att.clone()}
        decode_mel, _ = flow.inference_chunk(token=decode_tokens.unsqueeze(0), spk=xvector, cache=cache, last_chunk=True, n_timesteps=STEPS)

    est_cnn = cache["estimator_cnn_cache"]                                                      # (steps, depth, 2, 1024, 2)
    est_att = cache["estimator_att_cache"]                                                      # (steps, depth, 2, 8, 2P, 128)
    save(out, "prompt_tokens", prompt_tokens[0].numpy(), np.int32)
    save(out, "xvector", xvector[0].numpy(), np.float32)
    save(out, "prompt_mel", prompt_mel[0].numpy(), np.float32)
    save(out, "prompt_noise", prompt_noise[0].T.numpy(), np.float32)
    save(out, "prompt_mu", captured[0][0].numpy(), np.float32)
    save(out, "prompt_feat", feat[0].T.numpy(), np.float32)
    save(out, "conformer_cnn", cache["conformer_cnn_cache"][0].T.numpy(), np.float32)
    save(out, "conformer_kv", cache["conformer_att_cache"][:, 0].numpy(), np.float32)
    save(out, "estimator_cnn", est_cnn.permute(2, 0, 1, 4, 3).reshape(2, STEPS * DEPTH, 2, 1024).numpy(), np.float32)
    save(out, "estimator_kv", est_att.permute(2, 0, 1, 3, 4, 5).reshape(2, STEPS * DEPTH * 8, prompt_frames, 128).numpy(), np.float32)
    save(out, "decode_noise", decode_noise[0].T.numpy(), np.float32)
    save(out, "decode_mel", decode_mel[0].T.numpy(), np.float32)
    with open(os.path.join(out, "voice.json"), "w") as f:
        json.dump({"recording": os.path.basename(recording), "prompt_tokens": int(prompt_tokens.shape[1]), "prompt_frames": int(prompt_frames),
                   "decode_tokens": int(decode_tokens.shape[0]), "steps": STEPS}, f)
    print("prompt tokens", prompt_tokens.shape[1], "prompt frames", prompt_frames, "decode mel", tuple(decode_mel.shape))


if __name__ == "__main__":
    main(*sys.argv[1:6])
