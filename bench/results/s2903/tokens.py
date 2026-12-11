# #2903: greedy tokens of ab.sh's --dump-tokens files, on vs off: every slot's cached tokens equal over the common prefix (runs differ in
# their step counts only). usage: tokens.py <dir>
import json, sys, glob, re
for f in sorted(glob.glob(sys.argv[1] + '/tokens*_on*.jsonl')):
    g = f.replace('_on', '_off')
    A = json.loads(open(f).readline()); B = json.loads(open(g).readline())
    n = sum(min(len(a), len(b)) for a, b in zip(A['seqs'], B['seqs']))
    bad = sum(a[:min(len(a), len(b))] != b[:min(len(a), len(b))] for a, b in zip(A['seqs'], B['seqs']))
    print(f'{f.split("/")[-1]} vs off: {len(A["seqs"])} slots, {n} tokens compared, {bad} slots differ')
