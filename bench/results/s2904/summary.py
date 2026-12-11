# #2904: ab.sh's decode profiles: per file the step's GPU min (ms) and the mean µs per call of the expert GEMMs (gate / up, down), and the
# greedy tokens of each ws / base pair over their common prefix. usage: summary.py <dir>
import glob, json, re, sys
d = sys.argv[1]
for f in sorted(glob.glob(d + '/decode*.txt')):
    t = open(f).read()
    step = re.search(r'^\| \d+ \| [\d.]+ \| [^|]+\| [\d.]+ / [\d.]+, ([\d.]+)', t, re.M)
    calls = {}
    for m in re.finditer(r'([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+matmul-id \[(\S+)\] (\S+).*q4z decode', t):
        calls[m.group(4)] = (1000 * float(m.group(1)) / int(m.group(2)), float(m.group(3)))
    parts = ', '.join(f'{k} {v[0]:.1f} (min {v[1]:.1f})' for k, v in sorted(calls.items()))
    print(f'{f.split("/")[-1]:24} step GPU min {step.group(1) if step else "?"} ms; {parts}')
for f in sorted(glob.glob(d + '/tokens*_ws*.jsonl')):
    g = f.replace('_ws', '_base')
    A = json.loads(open(f).readline()); B = json.loads(open(g).readline())
    n = sum(min(len(a), len(b)) for a, b in zip(A['seqs'], B['seqs']))
    bad = sum(a[:min(len(a), len(b))] != b[:min(len(a), len(b))] for a, b in zip(A['seqs'], B['seqs']))
    print(f'{f.split("/")[-1]} vs base: {len(A["seqs"])} slots, {n} tokens compared, {bad} slots differ')
