#!/usr/bin/env python3
"""mlx-lm side of the #2236 Metal matrix (bench/s2236/run.sh), same protocol as `sharplight --bench N` and
`llama-bench -p N -n 0` / `-p 0 -n 64 -d N` (bench/s1251_matrix.sh, docs/benchmarks.md section 364):

  ppN  = N random prompt tokens from an empty cache, timed until the first generated token is on the host (tok/s = N / time),
         in chunks of --batch tokens (mlx-lm's prefill_step_size; 2,048 is also its default)
  tgN  = the 64 tokens after that first one (tok/s = 64 / time): decode at depth N. Depth 0 is a 1-token prompt, as
         `sharplight --bench 1` (its 64 steps run at depths 1-64; llama-bench -d 0 at 0-63).

Everything goes through mlx_lm.generate.generate_step, the loop behind mlx_lm.generate / stream_generate / the server: greedy
(its default sampler), a fresh prompt cache per run, f16 KV (no kv_bits), mx.async_eval pipelining as mlx-lm ships it. One
untimed run per point first (kernel compilation, buffer cache), then --reps timed runs; mean and sample standard deviation of the
per-run rates, as llama-bench reports them.

usage: mlx_bench.py <model dir> <name> [--pp 512,4096,16384] [--tg 0,4096,16384] [--reps 3] [--batch 2048] [--out f.json]
       mlx_bench.py <model dir> <name> --ppl wiki.test.raw [--out f.json]
--ppl: wikitext perplexity the way llama-perplexity -c 2048 --chunks 4 computes it (the text's tokens in windows of 2,048, BOS as
each window's first token where the tokenizer adds one, the second half of every window scored), for the quality gate.
Prints `RESULT {json}`; results.pp<N> / results.tg<N> hold tok_s_mean / tok_s_sd / runs, peak_gb is mx.get_peak_memory()."""
import argparse
import json
import math
import random
import statistics
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

DECODE_TOKENS = 64


def stats(rates):
    return {"tok_s_mean": statistics.mean(rates), "tok_s_sd": statistics.stdev(rates) if len(rates) > 1 else 0.0,
            "runs": rates}


def timed(model, tokens, batch, new):
    """(prefill seconds, decode seconds) of one generation from an empty cache: the time to the first token, then `new` more."""
    mx.clear_cache()
    gen = generate_step(mx.array(tokens), model, max_tokens=new + 1, prefill_step_size=batch)
    t0 = time.perf_counter()
    next(gen)
    t1 = time.perf_counter()
    for _ in range(new):
        next(gen)
    t2 = time.perf_counter()
    gen.close()
    return t1 - t0, t2 - t1


def perplexity(model, tokenizer, path, seq=2048, chunks=4):
    text = open(path, encoding="utf-8").read()
    ids = tokenizer.encode(text, add_special_tokens=False)
    # BOS where the model's prompts start with one: the tokenizer adds it, or the chat template writes it (Gemma; mlx-lm's
    # tokenizer does not add it by itself). The GGUF vocabularies say the same through add_bos (Gemma yes, Qwen no).
    probe = tokenizer.encode("a")
    template = getattr(tokenizer, "chat_template", None) or ""
    adds = bool(probe) and probe[0] == tokenizer.bos_token_id or "bos_token" in str(template)
    bos = tokenizer.bos_token_id if adds and tokenizer.bos_token_id is not None else None
    if bos is not None:
        ids = [bos] + ids
    nll, count = 0.0, 0
    for c in range(min(chunks, len(ids) // seq)):
        window = ids[c * seq:(c + 1) * seq]
        if bos is not None:
            window[0] = bos
        logits = model(mx.array(window)[None])[0].astype(mx.float32)
        first = seq // 2
        rows = logits[first:seq - 1]
        targets = mx.array(window[first + 1:seq])
        lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
        picked = mx.take_along_axis(lp, targets[:, None], axis=-1)
        nll -= picked.sum().item()
        count += seq - 1 - first
        mx.clear_cache()
    return {"ppl": math.exp(nll / count), "nll": nll / count, "predictions": count, "bos": bos is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("name")
    ap.add_argument("--pp", default="512,4096,16384")
    ap.add_argument("--tg", default="0,4096,16384")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ppl")
    ap.add_argument("--out")
    a = ap.parse_args()
    import mlx_lm
    t0 = time.time()
    model, tokenizer = load(a.model)
    res = {"name": a.name, "engine": "mlx-lm", "mlx_lm": mlx_lm.__version__, "mlx": mx.__version__, "load_s": time.time() - t0,
           "batch": a.batch, "results": {}}
    if a.ppl:
        res["ppl"] = perplexity(model, tokenizer, a.ppl)
    else:
        pps = [int(c) for c in a.pp.split(",") if c]
        tgs = [int(c) for c in a.tg.split(",") if c]
        rng = random.Random(1)
        timed(model, [rng.randrange(1000, 50000) for _ in range(512)], a.batch, 8)  # warm-up
        for n in sorted(set(pps) | set(tgs)):
            tokens = [rng.randrange(1000, 50000) for _ in range(max(n, 1))]
            new = DECODE_TOKENS if n in tgs else 0
            timed(model, tokens, a.batch, min(new, 4))
            mx.reset_peak_memory()
            runs = [timed(model, tokens, a.batch, new) for _ in range(a.reps)]
            point = {}
            if n in pps and n > 0:
                point[f"pp{n}"] = stats([n / p for p, _ in runs])
            if n in tgs:
                point[f"tg{n}"] = stats([DECODE_TOKENS / d for _, d in runs])
            for v in point.values():
                v["peak_gb"] = mx.get_peak_memory() / 1e9
            res["results"].update(point)
            print(json.dumps(point), flush=True)
    res["peak_gb"] = mx.get_peak_memory() / 1e9
    print("RESULT " + json.dumps(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
