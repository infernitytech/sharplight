"""Reference tensors for MiniCPM-o 4.5's token2wav (Step-Audio2's flow + HiFT) from openbmb's minicpmo-utils package, float32 on the CPU.

Usage:
    TORCHDYNAMO_DISABLE=1 python -I make_minicpmo_token2wav_reference.py <minicpmo_utils src> <MiniCPM-o-4_5 folder> <recording.wav> <out>

<minicpmo_utils src> is the src/ folder of the minicpmo-utils sdist (`pip download --no-deps minicpmo-utils`, 1.0.7): stepaudio2 and s3tokenizer are imported from
it without their package __init__ (which needs onnxruntime-gpu, torchaudio and hyperpyyaml). The MiniCPM-o-4_5 folder holds openbmb/MiniCPM-o-4_5-gguf's
token2wav-gguf/ (prompt_cache.gguf is the built-in voice) and openbmb/MiniCPM-o-4_5's assets/token2wav/ as token2wav/ (flow.pt, hift.pt,
speech_tokenizer_v2_25hz.onnx). Needs torch, numpy, scipy, einops, onnx and gguf.

The recording (16 kHz mono PCM16) is tokenized with the S3 tokenizer v2 (25 Hz) (or, given as a .bin, holds the i32 tokens, e.g. an earlier tokens.bin); the tokens are decoded the way MiniCPM-o streams them, as one last chunk
after the voice's prompt cache: flow.inference_chunk(last_chunk=True, n_timesteps=5) with the cached conformer / DiT keys and values, then the original
(non-causal) HiFTGenerator. Writes, time-major little-endian:
- tokens.bin (i32 [N]);
- mu.bin (f32 [2N, 80]): the encoder's mean (encoder_proj output);
- noise.bin (f32 [2N, 80]): the flow's starting noise (a seeded stand-in for the reference's unseeded rand_noise buffer, rows 302..);
- velocity0.bin / velocity0_uncond.bin (f32 [2N, 80]): the first Euler step's guided pair (cond, uncond);
- mel.bin (f32 [2N, 80]): the flow's mel;
- f0.bin (f32 [2N]), source_noise.bin (f32 [2N · 480, 9]): HiFT's F0 and SineGen2's Gaussian draws;
- audio.bin (f32 [samples]): the waveform; token2wav.json (counts).

Then the same tokens are streamed the way MiniCPM-o 4.5's generate loop calls Token2wav.stream (minicpmo-utils 1.0.6, the version whose stream runs the
original HiFT that openbmb/MiniCPM-o-4_5's assets ship): chunks of 25 tokens plus the next 3 as pre-lookahead (the buffer advances by 25), the rest as
the last chunk; after every chunk the estimator cache is trimmed to the prompt's frames plus the last 100 rows and the conformer cache to the prompt plus
the last 100 frames (50 tokens), both packed scales trimmed separately (1.0.7's fix of 1.0.6's conformer trim); HiFT vocodes the 8 cached mel frames in
front of each chunk, the cached source over their samples, cross-fades the first 3840 samples with the previous chunk's tail (Hamming window) and holds
back the last 3840 samples until the next chunk (the first chunk is preceded by 3840 samples of silence). Writes into stream/, per chunk i:
- chunk{i}_tokens.bin (i32), chunk{i}_mu.bin, chunk{i}_noise.bin (rand_noise at the estimator cache's offset), chunk{i}_mel.bin (f32 [2T, 80]);
- chunk{i}_source_noise.bin (f32 [frames · 480, 9], the cached mel frames included), chunk{i}_audio.bin (f32, what stream returns);
- stream.json (chunk sizes, the cache lengths after each chunk's trim).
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


def read_tokens(src, folder, recording):
    if recording.endswith(".bin"):
        return torch.from_numpy(np.fromfile(recording, dtype="<i4").copy())
    return speech_tokens(src, os.path.join(folder, "token2wav", "speech_tokenizer_v2_25hz.onnx"), read_wav(recording))


def stream_reference(flow, hift, cache, speaker, tokens, out, steps, depth, prompt_frames):
    """Token2wav.stream of minicpmo-utils 1.0.6 over MiniCPM-o's chunking, the conformer trim of 1.0.7."""
    out = os.path.join(out, "stream")
    os.makedirs(out, exist_ok=True)
    decoder = flow.decoder
    estimator = decoder.estimator
    decoder.rand_noise = torch.randn(1, 80, 50 * 600, generator=torch.Generator().manual_seed(4321))
    decoder.cnn_cache_buffer = torch.zeros(steps, depth, 2, 1024, 2)
    decoder.att_cache_buffer = torch.zeros(steps, depth, 2, 8, 1000, 128)
    estimator.att_cache_buffer = torch.zeros(depth, 2, 8, 1000, 128)
    stream_cache = {k: v.clone() for k, v in cache.items()}
    mel_cache_len, source_cache_len = 8, 8 * 480
    window = torch.from_numpy(np.hamming(2 * source_cache_len)).float()
    hift_cache = dict(mel=torch.zeros(1, 80, 0), source=torch.zeros(1, 1, 0), speech=torch.zeros(1, 0))
    layers = len(flow.encoder.encoders)
    captured = []
    hook = flow.encoder_proj.register_forward_hook(lambda m, i, o: captured.append(o.detach().clone()))
    draws = []
    original_randn_like = torch.randn_like

    def recording_randn_like(t, *args, **kwargs):
        value = original_randn_like(t, *args, **kwargs)
        if t.shape[-1] == 9:
            draws.append(value.clone())
        return value

    chunks = []
    buffer = tokens.tolist()
    calls = []
    while len(buffer) >= 25 + 3:
        calls.append((buffer[:28], False))
        buffer = buffer[25:]
    if buffer:
        calls.append((buffer, True))
    for index, (chunk, last) in enumerate(calls):
        offset = stream_cache["estimator_att_cache"].shape[4]
        frames = 2 * (len(chunk) if last else len(chunk) - 3)
        noise = decoder.rand_noise[:, :, offset:offset + frames]
        with torch.no_grad():
            mel, stream_cache = flow.inference_chunk(token=torch.tensor([chunk], dtype=torch.int32), spk=speaker, cache=stream_cache,
                                                     last_chunk=last, n_timesteps=steps)
        stream_cache = {k: v.clone() for k, v in stream_cache.items()}
        att = stream_cache["estimator_att_cache"]
        if att.shape[4] > prompt_frames + 100:
            stream_cache["estimator_att_cache"] = torch.cat([att[:, :, :, :, :prompt_frames], att[:, :, :, :, -100:]], dim=4)
        att = stream_cache["conformer_att_cache"]
        if att.shape[3] > prompt_frames + 100:
            token_cache = att[:layers, :, :, :att.shape[3] // 2]
            token_cache = torch.cat([token_cache[:, :, :, :prompt_frames // 2], token_cache[:, :, :, token_cache.shape[3] - 50:]], dim=3)
            mel_cache = torch.cat([att[layers:, :, :, :prompt_frames], att[layers:, :, :, att.shape[3] - 100:]], dim=3)
            stream_cache["conformer_att_cache"] = torch.cat([token_cache.repeat(1, 1, 1, 2, 1), mel_cache], dim=0)

        full_mel = torch.cat([hift_cache["mel"], mel], dim=2)
        torch.randn_like = recording_randn_like
        with torch.no_grad():
            speech, source = hift(full_mel, hift_cache["source"])
        torch.randn_like = original_randn_like
        first = hift_cache["speech"].shape[-1] == 0
        if not first:
            speech = speech.clone()
            speech[..., :source_cache_len] = speech[..., :source_cache_len] * window[:source_cache_len] + hift_cache["speech"][..., -source_cache_len:] * window[source_cache_len:]
        hift_cache = dict(mel=full_mel[..., -mel_cache_len:].clone(), source=source[:, :, -source_cache_len:].clone(),
                          speech=speech[:, -source_cache_len:].clone())
        if not last:
            speech = torch.cat([torch.zeros(1, source_cache_len), speech[:, :-source_cache_len]], dim=1) if first else speech[:, :-source_cache_len]

        save(out, f"chunk{index}_tokens", np.array(chunk), np.int32)
        save(out, f"chunk{index}_mu", captured[-1][0].numpy(), np.float32)
        save(out, f"chunk{index}_noise", noise[0].T.numpy(), np.float32)
        save(out, f"chunk{index}_mel", mel[0].T.numpy(), np.float32)
        save(out, f"chunk{index}_source_noise", draws[-1][0].numpy(), np.float32)
        save(out, f"chunk{index}_audio", speech[0].numpy(), np.float32)
        chunks.append({"tokens": len(chunk), "last": last, "mel_frames": int(mel.shape[-1]), "samples": int(speech.shape[-1]),
                       "estimator_cache": int(stream_cache["estimator_att_cache"].shape[4]),
                       "conformer_cache": int(stream_cache["conformer_att_cache"].shape[3])})
    hook.remove()
    with open(os.path.join(out, "stream.json"), "w") as f:
        json.dump({"chunks": chunks, "prompt_frames": int(prompt_frames)}, f)
    print("stream chunks", len(chunks), "samples", sum(c["samples"] for c in chunks))


def main(src, folder, recording, out):
    stub_packages(src)
    torch.manual_seed(0)
    from stepaudio2.cosyvoice2.flow.decoder_dit import DiT
    from stepaudio2.cosyvoice2.flow.flow import CausalMaskedDiffWithXvec
    from stepaudio2.cosyvoice2.flow.flow_matching import CausalConditionalCFM
    from stepaudio2.cosyvoice2.transformer.upsample_encoder_v2 import UpsampleConformerEncoderV2
    from stepaudio2.flashcosyvoice.modules.hifigan import HiFTGenerator

    os.makedirs(out, exist_ok=True)
    tokens = read_tokens(src, folder, recording)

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
    prompt_cache = {"conformer_cnn_cache": conformer_cnn.clone(), "conformer_att_cache": conformer_att.clone(),
                    "estimator_cnn_cache": est_cnn.clone(), "estimator_att_cache": est_att.clone()}

    frames = 2 * tokens.shape[0]
    noise = torch.randn(1, 80, frames, generator=torch.Generator().manual_seed(1234))
    decoder = flow.decoder
    decoder.rand_noise = torch.zeros(1, 80, prompt_frames + frames)
    decoder.rand_noise[:, :, prompt_frames:] = noise
    decoder.cnn_cache_buffer = torch.zeros(steps, depth, 2, 1024, 2)
    decoder.att_cache_buffer = torch.zeros(steps, depth, 2, 8, prompt_frames + frames, 128)
    estimator.att_cache_buffer = torch.zeros(depth, 2, 8, prompt_frames + frames, 128)

    captured = {}
    mu_hook = flow.encoder_proj.register_forward_hook(lambda m, i, o: [captured.setdefault("mu", o.detach().clone()), None][1])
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
    estimator.forward_chunk = original_chunk
    mu_hook.remove()
    stream_reference(flow, hift, prompt_cache, speaker, tokens, out, steps, depth, prompt_frames)


if __name__ == "__main__":
    main(*sys.argv[1:5])
