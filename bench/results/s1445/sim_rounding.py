#!/usr/bin/env python3
"""#1445 (docs/benchmarks/1445.md): which rounding of the BF16 MoE path moves it away from float32? Qwen3.6-35B-A3B (transformers'
qwen3_5_moe) in exact f32 arithmetic on one GPU: the bf16 weights are upcast (all but the expert banks at load, each expert's slice in the
expert loop; bf16 -> f32 is exact, so this is transformers' float32 run in 69 GB instead of 140), and the activations entering chosen
products are rounded to f16's 11 significant bits (no range limit, as Sharplight's row-ranged f16 copies), or K / V to f16 (the KV cache).
Prints PPL, KL / top-1 against the unrounded run (the first variant must be "none") and the router top-k sets that changed.

  PYTHONPATH=<accelerate> python3 sim_rounding.py <hf dir> --text wikitext2_test.txt --variants none,all,router,experts,dense+shared+head,kv,all@22
      [--dump hf-f32.f16]   (the unrounded logits in PplBench's --dump layout, for PplBench --compare)

Variant keys (joined with +): router (the router's input), experts (gate / up and down inputs), dense (attention / gated delta projections),
shared (the shared expert and its gate), head (lm_head), kv (K and V as f16), all (every product input); "@N" rounds to N bits instead of 11.
"""
import argparse
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODE = set()
BITS = [11]
ROUTES = []   # per router call: top-k ids [T, k] of the current pass


def round_bits(x, bits):
    m, e = torch.frexp(x)
    scale = float(1 << bits)
    return torch.ldexp(torch.round(m * scale) / scale, e)


def r16(x, key):
    return round_bits(x, BITS[0]) if key in MODE or "all" in MODE else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--text", required=True)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--seqs", type=int, default=16)
    ap.add_argument("--score-from", type=int, default=256)
    ap.add_argument("--variants", default="none,all,router,experts,dense")
    ap.add_argument("--dump", help="f16 logits of the unrounded run (PplBench --dump layout)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    ids = tok(open(args.text, encoding="utf-8").read(), add_special_tokens=False)["input_ids"][: args.seq * args.seqs]
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.bfloat16, device_map="cuda",
                                                 experts_implementation="eager").eval()
    for name, p in model.named_parameters():
        if ".experts." not in name:
            p.data = p.data.float()
    print("params f32 except experts; gpu GB", torch.cuda.memory_allocated() / 2**30, flush=True)

    experts_cls = router_cls = None
    for m in model.modules():
        n = type(m).__name__
        if n.endswith("MoeExperts"):
            experts_cls = type(m)
        if n.endswith("MoeTopKRouter"):
            router_cls = type(m)

    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        x = r16(hidden_states, "experts")
        mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        for e in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()[:, 0].tolist():
            pos, rows = torch.where(mask[e])
            gate, up = F.linear(x[rows], self.gate_up_proj[e].float()).chunk(2, dim=-1)
            h = r16(self.act_fn(gate) * up, "experts")
            y = F.linear(h, self.down_proj[e].float()) * top_k_weights[rows, pos, None]
            out.index_add_(0, rows, y)
        return out

    def router_forward(self, hidden_states):
        hidden_states = r16(hidden_states.reshape(-1, self.hidden_dim), "router")
        logits = F.linear(hidden_states, self.weight)
        probs = F.softmax(logits, dtype=torch.float, dim=-1)
        top, idx = torch.topk(probs, self.top_k, dim=-1)
        top /= top.sum(dim=-1, keepdim=True)
        ROUTES.append(idx.sort(dim=-1).values)
        return logits, top, idx

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    impl = model.config.get_text_config()._attn_implementation
    import importlib
    mod = importlib.import_module(type(model).__module__)
    inner = ALL_ATTENTION_FUNCTIONS[impl] if impl in ALL_ATTENTION_FUNCTIONS else mod.eager_attention_forward

    def attention(module, query, key, value, *a, **kw):
        if "kv" in MODE:
            key, value = key.half().float(), value.half().float()
        return inner(module, query, key, value, *a, **kw)

    if impl in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS[impl] = attention
    else:
        mod.eager_attention_forward = attention
    print("attention implementation", impl, flush=True)
    experts_cls.forward = experts_forward
    router_cls.forward = router_forward

    def linear_hook(key):
        def hook(module, inputs):
            return (r16(inputs[0], key),) + tuple(inputs[1:])
        return hook

    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            key = "shared" if "shared_expert" in name else "head" if name.endswith("lm_head") else "dense"
            m.register_forward_pre_hook(linear_hook(key))

    ref_logp, ref_routes = [], []
    dump = open(args.dump, "wb") if args.dump else None
    for variant in args.variants.split(","):
        MODE.clear()
        spec, _, bits = variant.partition("@")
        BITS[0] = int(bits) if bits else 11
        MODE.update(k for k in spec.split("+") if k != "none")
        kl_sum = kl99 = 0.0
        kls, agree, count, nll, flips, decisions = [], 0, 0, 0.0, 0, 0
        with torch.inference_mode():
            for s in range(args.seqs):
                ROUTES.clear()
                chunk = ids[s * args.seq:(s + 1) * args.seq]
                logits = model(torch.tensor([chunk], device="cuda")).logits[0].float()
                if variant == "none" and dump is not None:
                    dump.write(logits.half().cpu().numpy().astype(np.float16).tobytes())
                logp = torch.log_softmax(logits[args.score_from:-1], dim=-1)
                target = torch.tensor(chunk[args.score_from + 1:], device="cuda")
                nll -= logp.gather(1, target[:, None]).sum().item()
                count += logp.shape[0]
                routes = torch.stack(ROUTES)
                if variant == "none":
                    ref_logp.append(logp)
                    ref_routes.append(routes)
                else:
                    ref = ref_logp[s]
                    kl = (ref.exp() * (ref - logp)).sum(-1)
                    kls.append(kl)
                    agree += (ref.argmax(-1) == logp.argmax(-1)).sum().item()
                    differ = (routes != ref_routes[s]).any(-1)
                    flips += differ.sum().item()
                    decisions += differ.numel()
        if dump is not None and variant == "none":
            dump.close()
            dump = None
        ppl = math.exp(nll / count)
        if variant == "none":
            print(f"{variant}: PPL {ppl:.4f}", flush=True)
        else:
            k = torch.cat(kls)
            print(f"{variant}: PPL {ppl:.4f} KL mean {k.mean().item():.3e} median {k.median().item():.3e} 99% "
                  f"{k.quantile(0.99).item():.3e} top-1 {100.0 * agree / count:.2f} %; routes changed {flips}/{decisions} "
                  f"({100.0 * flips / decisions:.3f} %)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
