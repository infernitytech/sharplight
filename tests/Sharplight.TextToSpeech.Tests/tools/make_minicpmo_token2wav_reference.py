"""Reference tensors for MiniCPM-o 4.5's token2wav (Step-Audio2's flow + HiFT) from openbmb's minicpmo-utils package, float32 on the CPU.

Usage:
    TORCHDYNAMO_DISABLE=1 python -I make_minicpmo_token2wav_reference.py <minicpmo_utils src> <MiniCPM-o-4_5 folder> <recording.wav> <out>

<minicpmo_utils src> is the src/ folder of the minicpmo-utils sdist (`pip download --no-deps minicpmo-utils`, 1.0.7): stepaudio2 and s3tokenizer are imported from
it without their package __init__ (which needs onnxruntime-gpu, torchaudio and hyperpyyaml). The MiniCPM-o-4_5 folder holds openbmb/MiniCPM-o-4_5-gguf's
token2wav-gguf/ (prompt_cache.gguf is the built-in voice) and openbmb/MiniCPM-o-4_5's assets/token2wav/ as token2wav/ (flow.pt, hift.pt,
speech_tokenizer_v2_25hz.onnx). Needs torch, numpy, scipy, einops, onnx and gguf.

The recording (16 kHz mono PCM16) is tokenized with the S3 tokenizer v2 (25 Hz); the tokens are decoded the way MiniCPM-o streams them, as one last chunk
after the voice's prompt cache: flow.inference_chunk(last_chunk=True, n_timesteps=5) with the cached conformer / DiT keys and values, then the original
(non-causal) HiFTGenerator. Writes, time-major little-endian:
- tokens.bin (i32 [N]);
- mu.bin (f32 [2N, 80]): the encoder's mean (encoder_proj output);
- noise.bin (f32 [2N, 80]): the flow's starting noise (a seeded stand-in for the reference's unseeded rand_noise buffer, rows 302..);
- velocity0.bin / velocity0_uncond.bin (f32 [2N, 80]): the first Euler step's guided pair (cond, uncond);
- mel.bin (f32 [2N, 80]): the flow's mel;
- f0.bin (f32 [2N]), source_noise.bin (f32 [2N · 480, 9]): HiFT's F0 and SineGen2's Gaussian draws;
- audio.bin (f32 [samples]): the waveform; token2wav.json (counts).
"""
import json
import os
import sys
import types
import wave

import numpy as np
import torch


def save(out, name, array, dtype):
    np.ascontiguousarray(array, dtype=dtype).tofile(os.path.join(out, name + ".bin"))


def stub_packages(src):
    package = types.ModuleType("stepaudio2")
    package.__path__ = [os.path.join(src, "stepaudio2")]
    sys.modules["stepaudio2"] = package
    sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))
    sys.path.insert(0, src)


def gguf_tensors(path):
    import gguf
    reader = gguf.GGUFReader(path)
    return {t.name: np.array(t.data).reshape([int(x) for x in reversed(t.shape)]).copy() for t in reader.tensors}


def read_wav(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono PCM16 expected"
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def speech_tokens(src, onnx_path, audio):
    import s3tokenizer.utils as s3utils
    from s3tokenizer.model_v2 import S3TokenizerV2
    model = S3TokenizerV2("speech_tokenizer_v2_25hz")
    model.init_from_onnx(onnx_path)
    model.eval()
    mel = s3utils.log_mel_spectrogram(torch.from_numpy(audio))
    mels, lens = s3utils.padding([mel])
    with torch.no_grad():
        codes, code_lens = model.quantize(mels, lens)
    return codes[0, :code_lens[0]].to(torch.int32)


def main(src, folder, recording, out):
    stub_packages(src)
    torch.manual_seed(0)
    from stepaudio2.cosyvoice2.flow.decoder_dit import DiT
    from stepaudio2.cosyvoice2.flow.flow import CausalMaskedDiffWithXvec
    from stepaudio2.cosyvoice2.flow.flow_matching import CausalConditionalCFM
    from stepaudio2.cosyvoice2.transformer.upsample_encoder_v2 import UpsampleConformerEncoderV2
    from stepaudio2.flashcosyvoice.modules.hifigan import HiFTGenerator

    os.makedirs(out, exist_ok=True)
    tokens = speech_tokens(src, os.path.join(folder, "token2wav", "speech_tokenizer_v2_25hz.onnx"), read_wav(recording))

    encoder = UpsampleConformerEncoderV2(input_size=512, output_size=512, input_layer="linear", pre_lookahead_len=3, num_blocks=6, num_up_blocks=4,
                                         up_stride=2, up_scale_factor=2, attention_heads=8, pos_enc_layer_type="rel_pos_espnet",
                                         selfattention_layer_type="rel_selfattn", key_bias=True, linear_units=2048, normalize_before=True)
    estimator = DiT(in_channels=320, out_channels=80, mlp_ratio=4.0, depth=16, num_heads=8, head_dim=64, hidden_size=512)
    flow = CausalMaskedDiffWithXvec(input_size=512, output_size=80, spk_embed_dim=192, output_type="mel", vocab_size=6561, encoder=encoder,
                                    decoder=CausalConditionalCFM(estimator, inference_cfg_rate=0.7))
    flow.load_state_dict(torch.load(os.path.join(folder, "token2wav", "flow.pt"), map_location="cpu", weights_only=True), strict=True)
    flow.eval()

    cache = gguf_tensors(os.path.join(folder, "token2wav-gguf", "prompt_cache.gguf"))
    steps = 5
    depth = 16
    conformer_cnn = torch.from_numpy(cache["prompt_cache.conformer_cnn_cache"]).T.unsqueeze(0).contiguous()            # (1, 512, 6)
    conformer_att = torch.from_numpy(cache["prompt_cache.conformer_att_cache"]).unsqueeze(1).contiguous()              # (10, 1, 8, 302, 128)
    est_att = cache["prompt_cache.estimator_att_cache"]                                                                 # (2, 5·16·8, 302, 128)
    prompt_frames = est_att.shape[2]
    est_att = torch.from_numpy(est_att.reshape(2, steps, depth, 8, prompt_frames, 128)).permute(1, 2, 0, 3, 4, 5).contiguous()
    est_cnn = cache["prompt_cache.estimator_cnn_cache"]                                                                 # (2, 5·16, 2, 1024)
    est_cnn = torch.from_numpy(est_cnn.reshape(2, steps, depth, 2, 1024)).permute(1, 2, 0, 4, 3).contiguous()           # (5, 16, 2, 1024, 2)
    speaker = torch.from_numpy(cache["prompt_cache.spk_cb"]).unsqueeze(0)

    frames = 2 * tokens.shape[0]
    noise = torch.randn(1, 80, frames, generator=torch.Generator().manual_seed(1234))
    decoder = flow.decoder
    decoder.rand_noise = torch.zeros(1, 80, prompt_frames + frames)
    decoder.rand_noise[:, :, prompt_frames:] = noise
    decoder.cnn_cache_buffer = torch.zeros(steps, depth, 2, 1024, 2)
    decoder.att_cache_buffer = torch.zeros(steps, depth, 2, 8, prompt_frames + frames, 128)
    estimator.att_cache_buffer = torch.zeros(depth, 2, 8, prompt_frames + frames, 128)

    captured = {}
    flow.encoder_proj.register_forward_hook(lambda m, i, o: captured.setdefault("mu", o.detach().clone()))
    original_chunk = estimator.forward_chunk

    def recording_chunk(*args, **kwargs):
        result = original_chunk(*args, **kwargs)
        captured.setdefault("velocity0", result[0].detach().clone())
        return result

    estimator.forward_chunk = recording_chunk
    with torch.no_grad():
        mel, _ = flow.inference_chunk(token=tokens.unsqueeze(0), spk=speaker, cache={
            "conformer_cnn_cache": conformer_cnn, "conformer_att_cache": conformer_att,
            "estimator_cnn_cache": est_cnn, "estimator_att_cache": est_att}, last_chunk=True, n_timesteps=steps)

    hift = HiFTGenerator()
    hift.load_state_dict(torch.load(os.path.join(folder, "token2wav", "hift.pt"), map_location="cpu", weights_only=True), strict=True)
    hift.eval()
    draws = {}
    original_randn_like = torch.randn_like

    def recording_randn_like(t, *args, **kwargs):
        value = original_randn_like(t, *args, **kwargs)
        if t.shape[-1] == 9:
            draws.setdefault("source_noise", value.clone())
        return value

    torch.randn_like = recording_randn_like
    with torch.no_grad():
        f0 = hift.f0_predictor(mel)
        audio, _ = hift(speech_feat=mel)
    torch.randn_like = original_randn_like

    save(out, "tokens", tokens.numpy(), np.int32)
    save(out, "mu", captured["mu"][0].numpy(), np.float32)
    save(out, "noise", noise[0].T.numpy(), np.float32)
    velocity = captured["velocity0"]
    save(out, "velocity0", velocity[0].T.numpy(), np.float32)
    save(out, "velocity0_uncond", velocity[1].T.numpy(), np.float32)
    save(out, "mel", mel[0].T.numpy(), np.float32)
    save(out, "f0", f0[0].numpy(), np.float32)
    save(out, "source_noise", draws["source_noise"][0].numpy(), np.float32)
    save(out, "audio", audio[0].numpy(), np.float32)
    with open(os.path.join(out, "token2wav.json"), "w") as f:
        json.dump({"recording": os.path.basename(recording), "tokens": int(tokens.shape[0]), "mel_frames": int(mel.shape[-1]),
                   "samples": int(audio.shape[-1]), "prompt_frames": int(prompt_frames), "steps": steps, "sample_rate": 24000}, f)
    print("tokens", tokens.shape[0], "mel", tuple(mel.shape), "samples", audio.shape[-1])


if __name__ == "__main__":
    main(*sys.argv[1:5])
