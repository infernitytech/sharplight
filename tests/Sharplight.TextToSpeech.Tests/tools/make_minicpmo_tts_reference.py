"""Reference speech tokens of MiniCPM-o 4.5's TTS (MiniCPMTTS of openbmb/MiniCPM-o-4_5's remote code), float32 on the CPU, for a fixed hidden-state input.

Usage:
    python -I make_minicpmo_tts_reference.py <remote code folder> <weights> <out> [--text TEXT] [--max-tokens N] [--seed S]
    python -I make_minicpmo_tts_reference.py <remote code folder> <weights> <out> --streaming 10 [--text TEXT] [--max-tokens N] [--seed S]

<remote code folder> holds openbmb/MiniCPM-o-4_5's modeling_minicpmo.py, configuration_minicpmo.py, utils.py, modeling_navit_siglip.py, processing_minicpmo.py,
tokenization_minicpmo_fast.py, config.json and tokenizer.json; it is imported as a package (the files import each other relatively). Run the remote code
sandboxed (`env -i HOME=$HOME HF_HUB_OFFLINE=1 ...`). <weights> is either openbmb/MiniCPM-o-4_5-gguf's tts/MiniCPM-o-4_5-tts-F16.gguf (the weights the engine
runs: the llama converter's permuted q / k rows are permuted back, head_code is stored transposed with its weight norm folded) or a safetensors file with the
checkpoint's tts.* tensors (bf16; head_code's weight norm as in the checkpoint). Needs torch, transformers (4.51), tokenizers, safetensors and gguf.

The condition follows MiniCPMO._generate_speech_non_streaming (condition_type hidden_text_merge): emb_text(the text's LLM tokens) + L2-normalized
projector_semantic(LLM hidden states), then emb_text(text_eos_token_id) and emb_text(audio_bos_token_id). The hidden states are seeded N(0, 2^2) rows of width
llm_dim: a fixed input, not a real LLM's. MiniCPMTTS.generate runs with the release's TTSSamplingParams (temperature 0.8, top_p 0.85, top_k 25, repetition
penalty 1.05 over the last 16 tokens) and min_new_token 50, with torch.multinomial replaced by argmax: the warpers keep the arg max, so the tokens are the greedy
choice after the repetition penalty. Writes, little-endian:
- text_tokens.bin (i32 [T]): the text's LLM tokens (tokenizer.json, no special tokens);
- hidden.bin (f32 [T, 4096]): the hidden states;
- condition.bin (f32 [T + 2, 768]): the condition rows;
- logits0.bin (f32 [6562]): the first step's logits (before any processing);
- speech_tokens.bin (i32 [N]): the generated S3 tokens (without the end token, as generate returns them);
- tts.json (counts and settings).

With --streaming N (#1158) the text instead goes through utils.TTSStreamingGenerator.generate_with_buffer in chunks of N tokens, as
MiniCPMO.streaming_generate feeds it (generate_chunk_size 10; the last chunk with text_finished=True, so it ends in text_eos), with the release's
gen_logits processors / warpers and the same argmax draw; --max-tokens is each chunk's max_new_token. Writes text_tokens.bin, hidden.bin and
- stream_chunks.bin (i32 [C, 2]): per text chunk its token count and the number of speech tokens generated for it;
- stream_logits.bin (f32 [C, 6562]): each chunk's first step's logits (after its condition rows, before any processing);
- stream_tokens.bin (i32 [N]): all generated S3 tokens in order (without the end tokens);
- stream.json (counts and settings).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch


def load_remote(folder):
    parent, name = os.path.split(os.path.abspath(folder))
    if not os.path.exists(os.path.join(folder, "__init__.py")):
        open(os.path.join(folder, "__init__.py"), "w").close()
    sys.path.insert(0, parent)
    modeling = __import__(name + ".modeling_minicpmo", fromlist=["MiniCPMTTS"])
    configuration = __import__(name + ".configuration_minicpmo", fromlist=["MiniCPMTTSConfig"])
    utils = __import__(name + ".utils", fromlist=["TTSSamplingParams"])
    return modeling, configuration, utils


def permute_back(w, heads):
    # llama.cpp's LlamaModel.permute, inverted: GGUF rows (pairs interleaved per head) -> HF rows (halves).
    return w.reshape(heads, w.shape[0] // heads // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def gguf_state(path, heads):
    import gguf

    reader = gguf.GGUFReader(path)
    state = {}
    for t in reader.tensors:
        a = np.array(t.data).astype(np.float32).reshape([int(x) for x in reversed(t.shape)])
        state[t.name] = torch.from_numpy(a.copy())
    out = {
        "emb_text.weight": state["emb_text.weight"],
        "emb_code.0.weight": state["emb_code.0.weight"],
        "model.norm.weight": state["output_norm.weight"],
    }
    for prefix in ("projector_semantic", "projector_spk"):
        for part in ("linear1", "linear2"):
            for kind in ("weight", "bias"):
                out[f"{prefix}.{part}.{kind}"] = state[f"{prefix}.{part}.{kind}"]
    names = {
        "attn_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
    }
    layer = 0
    while f"blk.{layer}.attn_q.weight" in state:
        for g, h in names.items():
            w = state[f"blk.{layer}.{g}.weight"]
            if g in ("attn_q", "attn_k"):
                w = permute_back(w, heads)
            out[f"model.layers.{layer}.{h}.weight"] = w
        layer += 1
    head = state["head_code.0.weight"]  # [768, 6562]: stored transposed
    return out, head.t().contiguous()


def safetensors_state(path):
    from safetensors.torch import load_file

    raw = load_file(path)
    out = {k[len("tts."):]: v.float() for k, v in raw.items() if k.startswith("tts.")}
    g = out.pop("head_code.0.parametrizations.weight.original0")
    v = out.pop("head_code.0.parametrizations.weight.original1")
    out.pop("model.embed_tokens.weight", None)
    return out, g * v / v.norm(dim=1, keepdim=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("remote")
    parser.add_argument("weights")
    parser.add_argument("out")
    parser.add_argument("--text", default="Hello! This is MiniCPM-o speaking with its own voice.")
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--seed", type=int, default=992)
    parser.add_argument("--streaming", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    modeling, configuration, utils = load_remote(args.remote)
    with open(os.path.join(args.remote, "config.json")) as f:
        tts_config = json.load(f)["tts_config"]
    config = configuration.MiniCPMTTSConfig(**tts_config)
    config.attn_implementation = "eager"
    tts = modeling.MiniCPMTTS(config=config, audio_tokenizer=None).float().eval()
    if args.weights.endswith(".gguf"):
        state, head = gguf_state(args.weights, config.num_attention_heads)
    else:
        state, head = safetensors_state(args.weights)
    torch.nn.utils.parametrize.remove_parametrizations(tts.head_code[0], "weight")
    tts.head_code[0].weight.data.copy_(head)
    missing, unexpected = tts.load_state_dict(state, strict=False)
    missing = [m for m in missing if not m.startswith("head_code.") and m != "model.embed_tokens.weight"]
    if missing or unexpected:
        raise SystemExit(f"missing {missing}, unexpected {unexpected}")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(args.remote, "tokenizer.json"))
    text_tokens = tokenizer.encode(args.text, add_special_tokens=False).ids
    rng = np.random.default_rng(args.seed)
    hidden = (rng.standard_normal((len(text_tokens), config.llm_dim)) * 2.0).astype(np.float32)

    if args.streaming > 0:
        streaming(args, modeling, utils, tts, config, text_tokens, hidden)
        return

    # MiniCPMO._generate_speech_non_streaming, condition_type hidden_text_merge.
    llm_embeds = tts.emb_text(torch.tensor(text_tokens, dtype=torch.long))
    hidden_embeds = tts.projector_semantic(torch.from_numpy(hidden))
    if config.normalize_projected_hidden:
        hidden_embeds = torch.nn.functional.normalize(hidden_embeds, p=2, dim=-1)
    tts_embeds = llm_embeds + hidden_embeds
    text_eos = tts.emb_text(torch.tensor([config.text_eos_token_id], dtype=torch.long))
    audio_bos = tts.emb_text(torch.tensor([config.audio_bos_token_id], dtype=torch.long))
    condition = torch.cat([tts_embeds, text_eos, audio_bos], dim=0).unsqueeze(0)

    first = tts.model(inputs_embeds=condition, use_cache=False).last_hidden_state
    logits0 = tts.head_code[0](first)[0, -1]

    multinomial = torch.multinomial
    torch.multinomial = lambda scores, num_samples=1, **_: scores.argmax(dim=-1, keepdim=True)
    try:
        params = utils.TTSSamplingParams()
        result = tts.generate(
            inputs_embeds=condition,
            eos_token=torch.tensor([config.num_audio_tokens - 1], dtype=torch.long),
            max_new_token=args.max_tokens,
            show_tqdm=False,
            sampling_params=params,
        )
    finally:
        torch.multinomial = multinomial
    speech = result.new_ids.squeeze(0).squeeze(-1).tolist()

    os.makedirs(args.out, exist_ok=True)

    def save(name, array, dtype):
        np.ascontiguousarray(array, dtype=dtype).tofile(os.path.join(args.out, name + ".bin"))

    save("text_tokens", text_tokens, np.int32)
    save("hidden", hidden, np.float32)
    save("condition", condition[0].numpy(), np.float32)
    save("logits0", logits0.numpy(), np.float32)
    save("speech_tokens", speech, np.int32)
    info = {
        "text": args.text,
        "weights": os.path.basename(args.weights),
        "text_tokens": len(text_tokens),
        "speech_tokens": len(speech),
        "finished": bool(result.finished),
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "sampling": {k: getattr(params, k) for k in ("temperature", "top_p", "top_k", "repetition_penalty", "win_size")},
        "min_new_token": 50,
    }
    with open(os.path.join(args.out, "tts.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))
    print("tokens:", speech)


def streaming(args, modeling, utils, tts, config, text_tokens, hidden):
    params = utils.TTSSamplingParams()
    warpers, processors = modeling.gen_logits(
        num_code=config.num_audio_tokens, repetition_penalty=params.repetition_penalty, top_p=params.top_p, top_k=params.top_k
    )
    generator = utils.TTSStreamingGenerator(
        model=tts,
        temperature=params.temperature,
        eos_token=torch.tensor([config.num_audio_tokens - 1], dtype=torch.long),
        chunk_size=25,
        logits_processors=processors,
        logits_warpers=warpers,
    )
    steps = []
    head = tts.head_code[0]
    original = head.forward
    head.forward = lambda x: steps.append(original(x)[0, -1].clone()) or steps[-1].view(1, 1, -1)
    multinomial = torch.multinomial
    torch.multinomial = lambda scores, num_samples=1, **_: scores.argmax(dim=-1, keepdim=True)
    chunks, firsts, tokens = [], [], []
    try:
        n = args.streaming
        for begin in range(0, max(len(text_tokens), 1), n):
            ids = text_tokens[begin : begin + n]
            last = begin + n >= len(text_tokens)
            llm_embeds = tts.emb_text(torch.tensor(ids, dtype=torch.long))
            hidden_embeds = tts.projector_semantic(torch.from_numpy(hidden[begin : begin + n]))
            if config.normalize_projected_hidden:
                hidden_embeds = torch.nn.functional.normalize(hidden_embeds, p=2, dim=-1)
            condition = (llm_embeds + hidden_embeds).unsqueeze(0)
            before = len(steps)
            produced = len(generator.all_generated_tokens)
            for batch, _ in generator.generate_with_buffer(condition=condition, text_finished=last, max_new_token=args.max_tokens):
                pass
            firsts.append(steps[before].numpy())
            chunks.append([len(ids), len(generator.all_generated_tokens) - produced])
    finally:
        torch.multinomial = multinomial
        head.forward = original
    tokens = [int(t.reshape(-1)[0]) for t in generator.all_generated_tokens]

    os.makedirs(args.out, exist_ok=True)

    def save(name, array, dtype):
        np.ascontiguousarray(array, dtype=dtype).tofile(os.path.join(args.out, name + ".bin"))

    save("text_tokens", text_tokens, np.int32)
    save("hidden", hidden, np.float32)
    save("stream_chunks", chunks, np.int32)
    save("stream_logits", np.stack(firsts), np.float32)
    save("stream_tokens", tokens, np.int32)
    info = {
        "text": args.text,
        "weights": os.path.basename(args.weights),
        "text_tokens": len(text_tokens),
        "text_chunk": args.streaming,
        "chunks": chunks,
        "speech_tokens": len(tokens),
        "chunk_max_tokens": args.max_tokens,
        "seed": args.seed,
        "attention_type": config.attention_type,
        "sampling": {k: getattr(params, k) for k in ("temperature", "top_p", "top_k", "repetition_penalty", "win_size")},
    }
    with open(os.path.join(args.out, "stream.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))
    print("tokens:", tokens)


if __name__ == "__main__":
    main()
