"""KL(llama.cpp || Sharplight) on the same model file: llama-perplexity's --kl-divergence-base output against a PplBench dump (Sharplight Server repository, bench/PplBench) (#1396).

Usage: python -I llama_kld_compare.py <llama.kld> <sharplight.f16> <sharplight.ids>
  llama-perplexity -m F -f text -c 512 -b 512 --chunks 16 --kl-divergence-base llama.kld
  PplBench F --text text --seq 512 --chunk 512 --tokens 8192 --score-from 256 --bos auto --dump sharplight.f16 --dump-seqs 16 --ids sharplight.ids
Checks that both scored the same tokens, then prints both PPLs, the mean / median / 99 % / max KL and the top-1 agreement over the scored rows
(the second half of each context). llama.cpp stores log-probabilities as uint16 over the 16 nats below the top logit; values at that floor are
dropped from its distribution (renormalized), and a target token at the floor counts with the floor's log-probability, so the llama.cpp PPL
printed here is a little lower than llama-perplexity's own "Final estimate" (the exact figure).
Compare the KL with llama.cpp against itself (llama-perplexity --kl-divergence at another -ub) before calling a difference real.
"""
import struct, sys
import numpy as np
kld_path, dump_path, ids_path = sys.argv[1:4]
f = open(kld_path, 'rb')
assert f.read(8) == b'_logits_'
n_ctx, n_vocab, n_chunk = struct.unpack('<iii', f.read(12))
tokens = np.frombuffer(f.read(4 * n_chunk * n_ctx), np.int32).reshape(n_chunk, n_ctx)
ours_ids = np.array([int(x) for x in open(ids_path).read().strip().split(',')], np.int32)
print('n_ctx', n_ctx, 'vocab', n_vocab, 'chunks', n_chunk, 'tokens identical:', np.array_equal(ours_ids[:tokens.size], tokens.ravel()))
nv = 2 * ((n_vocab + 1) // 2) + 4
first = n_ctx // 2
rows = n_ctx - 1 - first
dump = np.memmap(dump_path, np.float16, 'r')
vocab_sl = dump.size // (n_chunk * n_ctx)
dump = dump.reshape(n_chunk, n_ctx, vocab_sl)
kls, top1, nll_l, nll_s = [], 0, [], []
for c in range(n_chunk):
    raw = np.frombuffer(f.read(2 * nv * rows), np.uint16).reshape(rows, nv)
    hdr = raw[:, :4].copy().view(np.float32)
    scale, minlp = hdr[:, 0:1], hdr[:, 1:2]
    q = raw[:, 4:4 + n_vocab].astype(np.float64)
    lp_l = np.where(q > 0, minlp + scale * q, -np.inf)   # values at the floor are dropped (as llama-perplexity's KL does)
    lg = dump[c, first:first + rows, :n_vocab].astype(np.float64)
    lp_s = lg - lg.max(1, keepdims=True)
    lp_s -= np.log(np.exp(lp_s).sum(1, keepdims=True))
    p_l = np.exp(lp_l)
    p_l /= p_l.sum(1, keepdims=True)
    lpl = np.log(np.maximum(p_l, 1e-300))
    kls.extend((p_l * (lpl - lp_s)).sum(1))
    top1 += int((lp_l.argmax(1) == lp_s.argmax(1)).sum())
    nxt = tokens[c, first + 1:first + 1 + rows]
    nll_s.extend(-lp_s[np.arange(rows), nxt])
    nll_l.extend(-np.where(q[np.arange(rows), nxt] > 0, lp_l[np.arange(rows), nxt], minlp[:, 0]))   # llama-perplexity's own NLL floor
kls = np.array(kls)
n = len(kls)
print(f'rows {n}  PPL llama {np.exp(np.mean(nll_l)):.4f}  PPL sharplight {np.exp(np.mean(nll_s)):.4f}')
print(f'KL mean {kls.mean():.5f}  median {np.median(kls):.5f}  p99 {np.percentile(kls, 99):.5f}  max {kls.max():.4f}  top-1 agreement {100 * top1 / n:.2f} %')
