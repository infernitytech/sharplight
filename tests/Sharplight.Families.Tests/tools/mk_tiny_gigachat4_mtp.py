"""Adds GigaChat4's multi-token-prediction (NextN) layer to a tiny-random-gigachat4 checkpoint (from mk_tiny_remote_code.py gigachat4, whose
remote code builds no MTP module) and writes the reference drafts of that layer (<out>/gigachat4_mtp_reference.json).

The layer follows ai-sage/GigaChat4-37B-A4B's model.layers.{num_hidden_layers}.*: eh_proj [H, 2H] reading [enorm(embedding) | hnorm(hidden)],
enorm / hnorm / shared_head.norm as GatedNorm (RMS norm times layernorm_gating_weight · sigmoid of a rank-16 projection), a latent-attention
decoder layer (gated output, sandwich GatedNorms) with a dense clamped-SwiGLU MLP, a DSA indexer that the draft does not use (nextn_is_sparse
false; random tensors, so the importer must drop them) and copies of the embedding and the LM head (shared_head.head, embed_tokens; the release's
copies equal the trunk's bit for bit).

Reference: the shipped remote code runs the trunk (final-norm hidden states from a hook on model.norm, the greedy next token "pending"); the
MTP layer is the remote code's own GigaChat4DecoderLayer built for an extra full-attention, dense-MLP layer without indexer, plus its GatedNorms.
Row i reads (hidden_i, token after i), the last prompt row's argmax is the first draft, and each further draft appends a row with the previous
draft and the head's own output (after shared_head.norm). Logits are soft-capped like the trunk's. Weights are stored in bf16 like the trunk's
and the reference runs in float32 on the rounded values. Prints the minimum top-2 logit gap.

Usage: mk_tiny_gigachat4_mtp.py <tiny-random-gigachat4 dir> <out dir>        (torch, transformers 5, safetensors)
"""
import copy
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remote_code_compat  # noqa: E402,F401

DRAFTS = 3
PROMPTS = [[1, 10000, 89701, 127207, 50782, 19539, 69480, 61744], [1, 2042, 777, 31337, 5000, 123, 4242], [1, 300, 301, 302, 300, 301, 302, 300, 301]]
SEED = int(os.environ.get("TINY_MTP_SEED", "7"))
WEIGHT_STD = float(os.environ.get("TINY_MTP_WEIGHT_STD", "0.08"))


def main():
    src, out = sys.argv[1], sys.argv[2]
    if os.path.abspath(src) != os.path.abspath(out):
        shutil.copytree(src, out, dirs_exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(src, trust_remote_code=True, dtype=torch.float32).eval()
    model.config._attn_implementation = "eager"
    code = sys.modules[type(model).__module__]
    c = model.config
    L, H = c.num_hidden_layers, c.hidden_size

    # The MTP layer: a full-attention layer after the trunk with a dense MLP and no indexer.
    mc = copy.deepcopy(c)
    mc.num_hidden_layers = L + 1
    mc.full_attention_layers = list(c.full_attention_layers) + [L]
    mc.layer_types = list(c.layer_types) + ["full_attention"]
    mc.first_k_dense_replace = L + 1
    mc.index_topk = None
    torch.manual_seed(SEED)
    layer = code.GigaChat4DecoderLayer(mc, L).eval()
    enorm, hnorm, head_norm = (code.build_norm(c, H) for _ in range(3))
    eh_proj = torch.nn.Linear(2 * H, H, bias=False)
    indexer = code.GigaChat4DSAIndexer(c)   # stored, not used by the draft
    modules = {"": layer, "enorm.": enorm, "hnorm.": hnorm, "shared_head.norm.": head_norm, "eh_proj.": eh_proj, "self_attn.indexer.": indexer}
    with torch.no_grad():
        for module in modules.values():
            for n, p in module.named_parameters():
                if p.dim() == 1 and ("norm" in n or n == "weight"):
                    p.copy_(1.0 + 0.3 * torch.randn_like(p))
                else:
                    p.copy_(torch.randn_like(p) * WEIGHT_STD)
                p.copy_(p.to(torch.bfloat16).float())   # the reference runs on the stored (bf16) values

    tensors = load_file(os.path.join(src, "model.safetensors"))
    prefix = f"model.layers.{L}."
    for mp, module in modules.items():
        for n, p in module.state_dict().items():
            if mp == "" and n.startswith("self_attn.indexer."):
                continue
            tensors[prefix + mp + n] = p.to(torch.bfloat16).contiguous()
    tensors[prefix + "shared_head.head.weight"] = tensors["lm_head.weight"].clone()
    tensors[prefix + "embed_tokens.weight"] = tensors["model.embed_tokens.weight"].clone()
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})

    embed, lm_head = model.model.embed_tokens.weight, model.lm_head.weight
    cap = float(getattr(c, "final_logit_softcapping", 0.0) or 0.0)
    captured = {}
    model.model.norm.register_forward_hook(lambda _m, _i, o: captured.__setitem__("hidden", o.detach()))

    def softcap(logits):
        return torch.tanh(logits / cap) * cap if cap > 0 else logits

    def run_head(hidden, tokens):
        n = tokens.shape[0]
        x = eh_proj(torch.cat([enorm(embed[tokens]), hnorm(hidden)], dim=-1))
        positions = torch.arange(n).view(1, n)
        position_embeddings = model.model.rotary_emb(x[None], positions)
        mask = torch.full((n, n), float("-inf")).triu(1).view(1, 1, n, n)
        o = layer(x[None], attention_mask=mask, position_ids=positions, position_embeddings=position_embeddings)
        o = o[0] if isinstance(o, tuple) else o
        normed = head_norm(o[0])
        return softcap(normed @ lm_head.T), normed

    cases, gaps = [], []
    with torch.no_grad():
        for prompt in PROMPTS:
            logits = model(input_ids=torch.tensor([prompt]), use_cache=False).logits[0]
            pending = int(logits[-1].argmax())
            hidden = captured["hidden"][0]
            tokens = torch.tensor(prompt[1:] + [pending])
            drafts = []
            for _ in range(DRAFTS):
                draft_logits, normed = run_head(hidden, tokens)
                top = draft_logits[-1].topk(2).values
                gaps.append(float(top[0] - top[1]))
                draft = int(draft_logits[-1].argmax())
                drafts.append(draft)
                hidden = torch.cat([hidden, normed[-1:]])
                tokens = torch.cat([tokens, torch.tensor([draft])])
            cases.append({"prompt": prompt, "pending": pending, "drafts": drafts})

    with open(os.path.join(out, "gigachat4_mtp_reference.json"), "w") as f:
        json.dump(cases, f, indent=1)
    print(json.dumps(cases))
    print(f"minimum top-2 logit gap {min(gaps):.3g}")


if __name__ == "__main__":
    main()
