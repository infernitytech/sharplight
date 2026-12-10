#!/usr/bin/env python3
"""#2844: distinct MoE experts per layer and decode step, counted with vLLM's router (enable_return_routed_experts).

A batched decode step of N rows routes N x top-k items; its expert GEMMs read the weights of the distinct experts among them, so the
step's MoE cost follows that count (#2769: gate / up 63 us at 75 experts, 118 us at 150 on the RTX PRO 6000). This script counts it
for the decode workloads of the per-kernel gap profiles (bench/results/s1021/profile.sh) and of the serving matrix:

  gen    the decode profile's workload of bench/s54_vllm_decode_profile.py --words (seed 1, the second, profiled set of prompts):
         --seqs prompts of --depth random-word tokens, greedy --steps tokens each. Prints distinct experts per layer of each decode
         step (the generated positions, all sequences at the same index = one step), the distinct generations, and with --dump the
         sequences (prompt + generated) in the --tokens format below, so the other engine can be checked on the same tokens.
  score  sequences from a file (JSON lines, BatchBench --dump-tokens: {"batch": B, "seqs": [[ids...]], "start": [..], "end": [..]}; the
         positions start..end-1 of each sequence are the inputs of the profiled decode steps): every sequence is prefilled once (one
         output token) and the routing of its positions read back. Step k = position start + k of every sequence.
  texts  prompt / completion texts of a serving run (loadgen.py --texts <file>: JSON lines {"prompt", "completion"}): groups of
         --group completions in send order stand for the requests decoding together; step k = the k-th completion token of each.

Routing is counted from vLLM's own router on both engines' tokens (same weights; the two engines' rounding may flip near-tied experts,
which does not move the count). Only the MoE layers are counted (layers whose captured ids are all zero are dense and skipped).

usage: python -I bench/s2844_routing.py <model dir> gen [--seqs 64] [--depth 256] [--steps 64] [--skip 5] [--dump out.jsonl]
       python -I bench/s2844_routing.py <model dir> score --tokens sl.jsonl [--compare --depth 256]
       python -I bench/s2844_routing.py <model dir> texts --texts serve.jsonl --group 16 [--max-steps 128]
"""
import argparse
import json
import os
import random
import statistics
import sys

import numpy as np

OUT = []


def say(text):
    """Prints a result line (and keeps it for --out, free of vLLM's log lines)."""
    print(text, flush=True)
    OUT.append(text)


def WORDS():
    """The prompt vocabulary of the serving benchmark's load generator (as bench/s54_vllm_decode_profile.py)."""
    return ("time year people way day man thing woman life child world school state family student group country problem hand part "
            "place case week company system program question work government number night point home water room mother area money story "
            "fact month lot right study book eye job word business issue side kind head house service friend father power hour game line "
            "end member law car city community name president team minute idea kid body information back parent face others level office "
            "door health person art war history party result change morning reason research girl guy moment air teacher force education").split()


def make_llm(a):
    from vllm import LLM
    kw = {k: v for k, v in (("moe_backend", a.moe_backend), ("kv_cache_dtype", a.kv)) if v}
    # vLLM's routed-experts output needs prefix caching on; every sequence here is unique (random words), so nothing is shared.
    return LLM(a.model, max_model_len=a.ctx, gpu_memory_utilization=a.gpu_util, max_num_seqs=max(a.seqs, 64), enable_prefix_caching=True,
               enable_return_routed_experts=True, **kw)


def routing(out):
    """[positions, layers, topk] expert ids of one request (prompt + generated positions as vLLM returns them)."""
    r = out.outputs[0].routed_experts
    if r is None:
        r = getattr(out, "routed_experts", None)
    if r is None:
        sys.exit("vLLM returned no routed_experts (enable_return_routed_experts unsupported for this model / backend?)")
    return np.asarray(r)


def per_step(rows):
    """rows: list over steps of [seqs, layers, topk] arrays -> list over steps of the mean distinct experts over MoE layers, and the per-layer
    means over the steps."""
    steps, layers = [], None
    for r in rows:
        moe = [l for l in range(r.shape[1]) if r[:, l, :].any()]
        d = [len(np.unique(r[:, l, :])) for l in moe]
        steps.append(statistics.mean(d))
        layers = np.array(d, dtype=float) if layers is None else layers + np.array(d)
    return steps, (layers / len(rows) if layers is not None else None)


def summary(title, steps, layers, items):
    say(f"{title}: {len(steps)} steps of {items} routed items; distinct experts per MoE layer and step: mean {statistics.mean(steps):.1f}, "
          f"min {min(steps):.1f}, max {max(steps):.1f} (first steps {', '.join(f'{s:.0f}' for s in steps[:6])}; last {', '.join(f'{s:.0f}' for s in steps[-3:])})")
    if layers is not None:
        say(f"  per layer (mean over steps): min {layers.min():.1f}, median {np.median(layers):.1f}, max {layers.max():.1f}")


def gen(a, llm):
    from vllm import SamplingParams, TokensPrompt
    rng = random.Random(1)
    tok = llm.get_tokenizer()

    def prompt():
        ids = []
        while len(ids) < a.depth:
            ids += tok.encode(" ".join(rng.choice(WORDS()) for _ in range(64)) + " ", add_special_tokens=False)
        return ids[:a.depth]

    # s54's run_vllm draws one set of prompts for the warm run and a second for the profiled one: use the second.
    [prompt() for _ in range(a.seqs)]
    prompts = [prompt() for _ in range(a.seqs)]
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts],
                        SamplingParams(max_tokens=a.steps, ignore_eos=True, temperature=0), use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    common = max(set(texts), key=texts.count)
    say(f"{len(set(texts))} distinct generations of {len(texts)}; most common ({texts.count(common)}x): {common[:120]!r}")
    say(f"distinct tokens per generation: mean {statistics.mean(len(set(o.outputs[0].token_ids)) for o in outs):.1f} of {a.steps}")
    rr = [routing(o) for o in outs]
    n = min(r.shape[0] for r in rr)
    say(f"routed_experts shape of request 0: {rr[0].shape} (prompt {a.depth} + generated {a.steps})")
    # The decode step that generates token k (k >= 1) feeds the token at position depth + k - 1.
    first = a.depth
    rows = [np.stack([r[first + k] for r in rr]) for k in range(a.skip, a.steps - 1) if first + k < n]
    steps, layers = per_step(rows)
    summary(f"vLLM greedy decode, {a.seqs} rows (first {a.skip} steps left out)", steps, layers, a.seqs * rr[0].shape[2])
    if a.dump:
        with open(a.dump, "w") as f:
            seqs = [list(p) + list(o.outputs[0].token_ids) for p, o in zip(prompts, outs)]
            f.write(json.dumps({"batch": a.seqs, "seqs": seqs, "start": [a.depth + a.skip] * a.seqs, "end": [len(s) - 1 for s in seqs],
                                "engine": "vllm"}) + "\n")


def score(a, llm):
    from vllm import SamplingParams, TokensPrompt
    for line in open(a.tokens):
        rec = json.loads(line)
        seqs, start, end = rec["seqs"], rec["start"], rec["end"]
        outs = llm.generate([TokensPrompt(prompt_token_ids=s[:e]) for s, e in zip(seqs, end)],
                            SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1 if a.compare else None), use_tqdm=False)
        rr = [routing(o) for o in outs]
        if a.compare:
            # Greedy check per token: is each token after the prompt vLLM's arg-max at its position (given the same history)? Where not,
            # how far below the top token was it (a near tie, which the two engines' rounding decides either way, or a real error).
            top, gaps = 0, []
            for s_, e, o in zip(seqs, end, outs):
                for p in range(a.depth, e):
                    lp = o.prompt_logprobs[p]
                    mine = lp[s_[p]]
                    if mine.rank == 1:
                        top += 1
                    else:
                        gaps.append(max(x.logprob for x in lp.values()) - mine.logprob)
            n = top + len(gaps)
            gaps.sort()
            say(f"  greedy check: {top} of {n} tokens after the prompt are vLLM's arg-max ({100 * top / n:.1f} %); the others lie "
                  f"{statistics.median(gaps) if gaps else 0:.3f} (median) / {gaps[int(0.9 * (len(gaps) - 1))] if gaps else 0:.3f} (p90) / "
                  f"{gaps[-1] if gaps else 0:.3f} (max) nats below vLLM's top token")
        k_max = min(e - s for s, e in zip(start, end))
        rows = [np.stack([r[s + k] for r, s in zip(rr, start)]) for k in range(k_max)]
        steps, layers = per_step(rows)
        tok = llm.get_tokenizer()
        gens = [tok.decode(s[st:e]) for s, st, e in zip(seqs, start, end)]
        common = max(set(gens), key=gens.count)
        say(f"{len(set(gens))} distinct step texts of {len(gens)}; most common ({gens.count(common)}x): {common[:120]!r}")
        say(f"  slot 0: {gens[0][:160]!r}")
        summary(f"{rec.get('engine', 'tokens')} batch {rec['batch']}, positions {min(start)}..{max(end) - 1}", steps, layers,
                len(seqs) * rr[0].shape[2])
        if a.compare:
            # The tokens after the prompt (--depth) against vLLM's greedy continuation of the same prompt: does each slot continue its
            # text as one greedy request does? (Exact agreement is not expected over many tokens: both engines' batch-dependent rounding.)
            gen_outs = llm.generate([TokensPrompt(prompt_token_ids=s[:a.depth]) for s in seqs],
                                    SamplingParams(max_tokens=max(len(s) for s in seqs) - a.depth, ignore_eos=True, temperature=0), use_tqdm=False)
            agree = []
            for s, o in zip(seqs, gen_outs):
                mine, ref = s[a.depth:], list(o.outputs[0].token_ids)
                n = 0
                while n < min(len(mine), len(ref)) and mine[n] == ref[n]:
                    n += 1
                agree.append(n)
            full = sum(1 for n, s in zip(agree, seqs) if n == len(s) - a.depth)
            say(f"  against vLLM greedy from the same {a.depth}-token prompts: common prefix mean {statistics.mean(agree):.1f} of "
                  f"{statistics.mean(len(s) - a.depth for s in seqs):.0f} tokens, median {statistics.median(agree):.0f}; {full} of {len(seqs)} identical")
            say(f"  slot 0 vLLM: {tok.decode(gen_outs[0].outputs[0].token_ids)[:160]!r}")


def texts(a, llm):
    from vllm import SamplingParams, TokensPrompt
    tok = llm.get_tokenizer()
    recs = [json.loads(l) for l in open(a.texts)]
    seqs, starts = [], []
    for r in recs:
        p = tok.encode(r["prompt"], add_special_tokens=False)
        c = tok.encode(r["completion"], add_special_tokens=False)[: a.max_steps]
        seqs.append(p + c)
        starts.append(len(p))
    outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], SamplingParams(max_tokens=1, temperature=0), use_tqdm=False)
    rr = [routing(o) for o in outs]
    distinct_tok = [len(set(s[st:])) for s, st in zip(seqs, starts)]
    say(f"{len(recs)} completions; distinct tokens per completion: mean {statistics.mean(distinct_tok):.1f} "
          f"(completion tokens mean {statistics.mean(len(s) - st for s, st in zip(seqs, starts)):.0f})")
    all_steps, all_layers = [], []
    for g in range(0, len(recs) - a.group + 1, a.group):
        idx = range(g, g + a.group)
        k_max = min(len(seqs[i]) - starts[i] for i in idx)
        rows = [np.stack([rr[i][starts[i] + k] for i in idx]) for k in range(a.skip, k_max)]
        if rows:
            s, l = per_step(rows)
            all_steps += s
            all_layers.append(l)
    summary(f"{os.path.basename(a.texts)}: groups of {a.group} completions", all_steps, np.mean(all_layers, axis=0) if all_layers else None,
            a.group * rr[0].shape[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("what", choices=("gen", "score", "texts"))
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--depth", type=int, default=256)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--skip", type=int, default=5)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--moe-backend")
    ap.add_argument("--kv")
    ap.add_argument("--dump")
    ap.add_argument("--out", help="also write the result lines (without vLLM's log) to this file")
    ap.add_argument("--compare", action="store_true", help="score: also compare each sequence's tokens after --depth with vLLM's greedy continuation")
    ap.add_argument("--tokens")
    ap.add_argument("--texts")
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=128)
    a = ap.parse_args()
    llm = make_llm(a)
    {"gen": gen, "score": score, "texts": texts}[a.what](a, llm)
    if a.out:
        with open(a.out, "a") as f:
            src = os.path.basename(a.tokens or a.texts or "")
            f.write("\n".join([f"# {a.what} {src} (vLLM router of {os.path.basename(a.model.rstrip('/'))})"] + OUT) + "\n")


if __name__ == "__main__":
    main()
