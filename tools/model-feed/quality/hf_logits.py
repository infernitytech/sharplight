#!/usr/bin/env python3
"""Reference logits from transformers for the feed quality check (#1368, docs/model-feed.md "Quality checks").

Reads the token ids PplBench wrote (--ids: one line, comma separated), cuts them into sequences of --seq tokens exactly as PplBench does
(each a fresh context) and writes the logits of every row of the first --dump-seqs sequences as f16, in PplBench's --dump layout, so
`PplBench --compare hf.f16 sharplight.f16 --vocab V --seq S --score-from N` gives the KL divergence of the BF16 package against
transformers. It also checks that transformers' tokenizer gives the same ids for the text (--text), and prints the PPL of the scored rows.

  python3 hf_logits.py <hf checkpoint dir> --ids bf16.ids --text wikitext2_test.txt --seq 512 --dump-seqs 8 --score-from 256 --out hf.f16
      [--dtype float32|bfloat16] [--device cpu|cuda|mps] [--bos auto|0|1]
"""
import argparse
import math
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--ids", required=True, help="PplBench --ids output")
    parser.add_argument("--text", help="the text PplBench tokenized: checks transformers' ids against it")
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--dump-seqs", type=int, default=8)
    parser.add_argument("--score-from", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bos", default="auto", choices=["auto", "0", "1"],
                        help="1: PplBench ran with a BOS as first token of every sequence (--bos 1); auto: when the ids start with the tokenizer's BOS")
    args = parser.parse_args()

    ids = [int(x) for x in open(args.ids).read().strip().split(",")]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    bos = args.bos == "1" or (args.bos == "auto" and tokenizer.bos_token_id is not None and ids[0] == tokenizer.bos_token_id)
    if args.text:
        text = open(args.text, encoding="utf-8").read()
        reference = tokenizer(text, add_special_tokens=False)["input_ids"]
        offset = 1 if bos else 0
        mine = ids[offset:]
        # The last id of a cut can differ (a token that continues past the cut), so compare all but it.
        n = min(len(mine), len(reference)) - 1
        mismatch = next((i for i in range(n) if mine[i] != reference[i]), None)
        if mismatch is None:
            print(f"ids: the first {n} token ids match transformers' tokenizer")
        else:
            print(f"ids: MISMATCH at {mismatch}: sharplight {mine[mismatch:mismatch + 8]} transformers {reference[mismatch:mismatch + 8]}")

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=dtype).to(args.device).eval()
    nll, count = 0.0, 0
    with open(args.out, "wb") as out, torch.inference_mode():
        for s in range(args.dump_seqs):
            chunk = ids[s * args.seq:(s + 1) * args.seq]
            if len(chunk) < args.seq:
                break
            if bos:
                chunk[0] = ids[0]
            logits = model(torch.tensor([chunk], device=args.device)).logits[0].float()
            out.write(logits.to(torch.float16).cpu().numpy().astype(np.float16).tobytes())
            logp = torch.log_softmax(logits, dim=-1)
            target = torch.tensor(chunk[1:], device=args.device)
            rows = logp[:-1].gather(1, target[:, None])[:, 0]
            scored = rows[args.score_from:]
            nll -= scored.sum().item()
            count += scored.numel()
            print(f"sequence {s}: PPL {math.exp(-scored.mean().item()):.4f}", flush=True)
    print(f"transformers {args.dtype} on {args.device}: {count} predictions, PPL {math.exp(nll / count):.4f}; vocab {logits.shape[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
