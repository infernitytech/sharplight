# usage: python3 -I sum.py <profile log>: GPU ms per step (minimum per launch summed) by kernel family, per profiled batch (#904)
import re, sys, collections
batch = None; acc = collections.OrderedDict()
for line in open(sys.argv[1]):
    m = re.match(r'--- profile batch (\d+)', line)
    if m: batch = int(m.group(1)); acc[batch] = collections.Counter(); continue
    m = re.match(r'\s+[\d.]+ ms\s+[\d.]+%\s+\d+x\s+min\s+([\d.]+) us\s+(.*)', line)
    if not m or batch is None: continue
    us, label = float(m.group(1)), m.group(2)
    s = re.match(r'(\S+)', label).group(1)
    shape = re.search(r'\[[^\]]*\](x2)?\s+\S+', label)
    key = s + ' ' + (shape.group(0) if shape and s.startswith('matmul') else '')
    acc[batch][key] += us / 1000; acc[batch]['TOTAL'] += us / 1000
for b, c in acc.items():
    print(f'batch {b}')
    for k, v in c.most_common(12): print(f'  {v:8.2f} ms  {k}')
