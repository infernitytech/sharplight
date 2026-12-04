# Summary of ab.sh's profiles: min µs of the gated norm, the merged GDN in-projection and conv1d_tokens, and the step GPU min (ms).
import re, sys, glob, os
d = sys.argv[1] if len(sys.argv) > 1 else 'bench/results/s1327/prof'
keys = {'norm': r'RmsNorm\+fused\[Silu,Mul\]', 'inproj': r'matmul \[5120→10240\+6144\]', 'conv': r'conv1d_tokens',
        'attn_in': r'matmul \[5120→12288\+1024\+1024\]'}
for f in sorted(glob.glob(os.path.join(d, '*.txt'))):
    t = open(f).read(); row = {}
    for k, p in keys.items():
        m = re.search(r'min\s+([\d.]+) us\s+[^\n]*' + p, t); row[k] = m.group(1) if m else '-'
    m = re.search(r'\| 0 \| 2048 \(8\) \|[^|]*\|[^|]*\| [\d.]+ / [\d.]+, ([\d.]+);', t); row['gpu'] = m.group(1) if m else '-'
    print(os.path.basename(f)[:-4], ' '.join(f'{k}={v}' for k, v in row.items()))
