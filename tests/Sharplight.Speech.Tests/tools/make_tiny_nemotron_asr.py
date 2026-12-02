"""Writes tiny-random-nemotron-3.5-asr: random weights in the layout of nvidia/nemotron-3.5-asr-streaming-0.6b (3 layers, width 64) with the release's
tokenizer, processor and generation files, for NemotronAsrLiveTests (#961).

Usage (venv with torch and transformers >= 5.23):
    python make_tiny_nemotron_asr.py <dir with the release's config.json, generation_config.json, processor_config.json, tokenizer*.json> <out dir>
"""
import json, shutil, sys, os, torch
from transformers import Nemotron3_5AsrForRNNT, Nemotron3_5AsrConfig
src, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(src, "config.json")))
e = cfg["encoder_config"]
e.update(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=3, subsampling_conv_channels=16)
cfg.update(decoder_hidden_size=32, prompt_intermediate_size=32)
torch.manual_seed(int(os.environ.get("TINY_SEED", "0")))
config = Nemotron3_5AsrConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "transformers_version", "dtype")})
model = Nemotron3_5AsrForRNNT(config).eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() > 1:
            p.normal_(0, 0.2 if "embed" not in n else 1.0)
        else:
            p.normal_(0, 0.1) if "bias" in n else None
# Readable output: the joint head favours blank and a few hundred word-start pieces (the rest far below), so the greedy text has words of varying
# length that start and end inside the streaming chunks.
tok = json.load(open(os.path.join(src, "tokenizer.json")))["model"]["vocab"]
pieces = tok.items() if isinstance(tok, dict) else [(t[0], i) for i, t in enumerate(tok)]
starts = sorted(i for piece, i in pieces if piece.startswith("\u2581") and len(piece) > 2 and piece[1:].isascii() and piece[1:].isalpha())
others = sorted(i for piece, i in pieces if not piece.startswith("\u2581") and len(piece) > 1 and piece.isascii() and piece.isalpha())
g = torch.Generator().manual_seed(1)
chosen = [starts[i] for i in torch.randperm(len(starts), generator=g)[:300].tolist()] + [others[i] for i in torch.randperm(len(others), generator=g)[:300].tolist()]
with torch.no_grad():
    model.encoder_projector.weight.mul_(float(os.environ.get("TINY_ENCODER_SCALE", "4")))
    model.decoder.decoder_projector.weight.mul_(0.25)
    head = model.joint.head
    head.bias.fill_(-30.0)
    head.bias[chosen] = 0.0
    head.weight.mul_(0.2)
    head.weight[chosen] *= 15.0
    head.weight[chosen] -= head.weight[chosen].mean(0, keepdim=True)
    head.bias[config.blank_token_id] = float(os.environ.get("TINY_BLANK_BIAS", "6"))
os.makedirs(out, exist_ok=True)
model.save_pretrained(out)
for f in ["generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"]:
    shutil.copy(os.path.join(src, f), out)
print("ok", sum(p.numel() for p in model.parameters()))
