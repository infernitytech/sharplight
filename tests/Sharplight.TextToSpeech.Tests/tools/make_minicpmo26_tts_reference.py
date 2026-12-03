"""Reference speech of MiniCPM-o 2.6's ChatTTS decoder (ConditionalChatTTS + DVAE + Vocos of openbmb/MiniCPM-o-2_6's remote code), float32 on the CPU.

Usage:
    python -I make_minicpmo26_tts_reference.py <remote code folder> <weights folder> <out> [--text TEXT] [--seed S] [--max-tokens N] [--logit-steps N]

<remote code folder> is a copy of openbmb/MiniCPM-o-2_6's code files (modeling_minicpmo.py, configuration_minicpm.py, utils.py, modeling_navit_siglip.py,
resampler.py, processing_minicpmo.py, image_processing_minicpmv.py, tokenization_minicpmo_fast.py, config.json) with assets/chattts_tokenizer/; it is imported
as a package (the files import each other relatively; an empty librosa module stands in for the streaming voice checker's import). Run it sandboxed
(`env -i HOME=$HOME HF_HUB_OFFLINE=1 ...`). <weights folder> holds model.safetensors with the checkpoint's tts.* tensors and assets/Vocos.pt as Vocos.pt.
Needs torch, transformers 4.44.2 (the release's pin: 4.51's LlamaModel rejects the tuple KV caches), safetensors, vocos (0.1), vector-quantize-pytorch and scipy / encodec / einops / einx (vocos' and the quantizer's imports).

The run is MiniCPMO._generate_mel_spec itself (on a stand-in for the MiniCPMO object): the text through the ChatTTS tokenizer and prepare_tts_text
([Stts] [spk_emb] text [Etts] [PAD]... [Ptts], 300 reserved text slots), the speaker row a seeded N(0, 2^2) vector of width llm_dim (a fixed input, not a
real LLM's hidden state at <|spk|>), chunked prefill_text / generate (25 tokens per call, temperatures 0.1 / 0.3 / 0.1 / 0.3, top-p 0.7, top-k 20, the end
token 625 masked for each call's first 10 steps) with torch.multinomial replaced by argmax (the warpers keep the arg max: greedy codes), then
decode_to_mel_specs (DVAE) and Vocos (initialize_vocos: 8 ConvNeXt layers of 512, ISTFT head with 'same' padding). Writes, little-endian:
- text_ids.bin (i32 [303]): the full ChatTTS input ids (bos, speaker placeholder, 300 text slots, audio bos); tts.json has the text token count;
- speaker.bin (f32 [llm_dim]): the speaker row (LLM hidden state stand-in);
- logits.bin (f32 [S, 4, 626]): the raw head outputs of the first S generation steps (S = --logit-steps; step 0 is the audio bos step);
- codes.bin (i32 [N, 4]): the generated codes (without the end row, as generate returns them);
- vq.bin (f32 [512, 2N]): the DVAE decoder's input (the quantizer's features, interleaved);
- mel.bin (f32 [100, 2N]): the mel spectrogram (decode_to_mel_specs);
- audio.bin (f32 [samples]): Vocos' waveform at 24 kHz;
- tts.json (counts and settings).
"""
import argparse
import json
import os
import sys
import types

import numpy as np
import torch


def load_remote(folder):
    parent, name = os.path.split(os.path.abspath(folder))
    if not os.path.exists(os.path.join(folder, "__init__.py")):
        open(os.path.join(folder, "__init__.py"), "w").close()
    sys.path.insert(0, parent)
    import transformers  # noqa: F401  (imported before the stub: transformers probes librosa's package spec)

    sys.modules.setdefault("librosa", types.ModuleType("librosa"))
    modeling = __import__(name + ".modeling_minicpmo", fromlist=["ConditionalChatTTS"])
    configuration = __import__(name + ".configuration_minicpm", fromlist=["ConditionalChatTTSConfig"])
    return modeling, configuration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code")
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--text", default="Hello! This is a short test of the speech decoder.")
    ap.add_argument("--seed", type=int, default=995)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--logit-steps", type=int, default=64)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    modeling, configuration = load_remote(args.code)
    os.makedirs(args.out, exist_ok=True)

    config = json.load(open(os.path.join(args.code, "config.json")))
    tts_config = configuration.ConditionalChatTTSConfig(**config["tts_config"])
    tts_config.attn_implementation = "eager"
    model = modeling.ConditionalChatTTS(tts_config).eval().float()
    from safetensors.torch import load_file

    state = {k[len("tts."):]: v.float() for k, v in load_file(os.path.join(args.weights, "model.safetensors")).items() if k.startswith("tts.")}
    model.load_state_dict(state, strict=True)

    from transformers import BertTokenizerFast

    tokenizer = BertTokenizerFast.from_pretrained(os.path.join(args.code, "assets", "chattts_tokenizer"))
    generator = torch.Generator().manual_seed(args.seed)
    speaker = torch.randn(1, tts_config.llm_dim, generator=generator) * 2.0

    host = types.SimpleNamespace()
    host.tts = model
    host.tts_processor = types.SimpleNamespace(text_tokenizer=tokenizer)
    host.device = torch.device("cpu")
    host.force_no_stop = False
    host._get_last_spk_embeds = lambda inputs, outputs: speaker
    for name in ("prepare_tts_text", "_build_streaming_mask"):
        setattr(host, name, types.MethodType(getattr(modeling.MiniCPMO, name), host))

    tts_text, text_tokens = host.prepare_tts_text(args.text)
    ids = tokenizer.encode(tts_text, add_special_tokens=False)
    assert len(ids) == 1 + tts_config.num_spk_embs + tts_config.streaming_text_reserved_len + 1, len(ids)

    logits = []
    hooks = [head.register_forward_hook(lambda m, i, o, k=k: logits.append((k, o[0, -1].clone()))) for k, head in enumerate(model.head_code)]
    vq = {}

    def keep_input(module, a, kw):
        vq["x"] = (kw["x"] if "x" in kw else a[0]).clone()

    hooks.append(model.dvae.decoder.register_forward_pre_hook(keep_input, with_kwargs=True))
    last = {}
    generate = model.generate

    def capture(*a, **kw):
        out = generate(*a, **kw)
        last["out"] = out
        return out

    model.generate = capture
    torch.multinomial = lambda scores, num_samples, **kw: scores.argmax(-1, keepdim=True)
    mel = modeling.MiniCPMO._generate_mel_spec(host, None, None, args.text, tts_max_new_tokens=args.max_tokens)
    for h in hooks:
        h.remove()
    codes = last["out"].new_ids[0].to(torch.int32).numpy()
    steps = len(logits) // 4
    table = torch.stack([torch.stack([logits[4 * s + k][1] for k in range(4)]) for s in range(steps)]).float().numpy()

    vocos = modeling.MiniCPMO.initialize_vocos(host, os.path.join(args.weights, "Vocos.pt"))
    audio = vocos.decode(mel.float()).squeeze().numpy()

    np.asarray(ids, dtype=np.int32).tofile(os.path.join(args.out, "text_ids.bin"))
    speaker[0].numpy().astype(np.float32).tofile(os.path.join(args.out, "speaker.bin"))
    table[: args.logit_steps].astype(np.float32).tofile(os.path.join(args.out, "logits.bin"))
    codes.astype(np.int32).tofile(os.path.join(args.out, "codes.bin"))
    vq["x"][0].float().numpy().astype(np.float32).tofile(os.path.join(args.out, "vq.bin"))
    mel[0].float().numpy().astype(np.float32).tofile(os.path.join(args.out, "mel.bin"))
    audio.astype(np.float32).tofile(os.path.join(args.out, "audio.bin"))
    json.dump(
        {
            "text": args.text,
            "text_tokens": text_tokens,
            "seed": args.seed,
            "steps": steps,
            "logit_steps": min(args.logit_steps, steps),
            "codes": int(codes.shape[0]),
            "finished": bool(last["out"].finished),
            "mel_frames": int(mel.shape[-1]),
            "samples": int(audio.shape[-1]),
            "llm_dim": tts_config.llm_dim,
        },
        open(os.path.join(args.out, "tts.json"), "w"),
        indent=1,
    )
    print(json.dumps({"codes": int(codes.shape[0]), "steps": steps, "finished": bool(last["out"].finished), "samples": int(audio.shape[-1])}))


if __name__ == "__main__":
    main()
