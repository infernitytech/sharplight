# #2903: per-call µs of the expert products (mean of the profile: total / calls) and the step's GPU min ms of ab.sh's BatchBench outputs,
# on vs off (compact vs stored expert stacks), per file kind. usage: summary.py <dir>
import re, sys, glob, collections
rows = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob(sys.argv[1] + '/*.txt')):
    m = re.match(r'(.*)_(on|off)(\d+)\.txt', f.split('/')[-1])
    if not m:
        continue
    kind, v = m.group(1), m.group(2)
    text = open(f).read()
    g = re.search(r'\| [^|]*\|[^|]*\| [\d.]+ \| \d+ / \d+ \| [\d.]+ / [\d.]+, ([\d.]+);', text) or re.search(r'\| \d+ \| [\d.]+ \| \d+ / \d+ \| [\d.]+ / [\d.]+, ([\d.]+);', text)
    if g:
        rows[kind]['step GPU min ms'].append((v, float(g.group(1))))
    for l in text.splitlines():
        p = re.match(r'\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(matmul-id\S* \[\S+\]\S*).*? (q4z decode|native mmq|int-dot moe_mmvq|gemm-cm2)', l)
        if p and float(p.group(3)) > 1:
            rows[kind][p.group(4).replace('q4z_g32c', 'q4z_g32') + ' ' + p.group(5)].append((v, float(p.group(1)) * 1000 / int(p.group(2))))
for kind, d in rows.items():
    print(f'## {kind}')
    for name, vals in d.items():
        on = [x for v, x in vals if v == 'on']; off = [x for v, x in vals if v == 'off']
        if on and off:
            a, b = min(off), min(on)
            print(f'| {kind} | {name} | {", ".join(f"{x:.1f}" for x in off)} | {", ".join(f"{x:.1f}" for x in on)} | {(b / a - 1) * 100:+.1f} % |')
