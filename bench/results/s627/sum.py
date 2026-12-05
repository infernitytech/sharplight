# usage: sum.py <dir> [base arm, default MV+MQ] [kernel regex] : per model, step GPU min ms and per-kernel mean us per call (profiles) for each
# arm, as the median over rounds of arm / base (same round) in percent [min..max]; kernels whose base time is below 1 % of the step are left out
# unless they match the regex.
import sys, re, glob, collections, statistics as st
d = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else 'MV+MQ'; keep = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
steps = collections.defaultdict(dict); kern = collections.defaultdict(dict); share = {}
for f in glob.glob(d + '/*-r*-*.txt'):
    m = re.match(r'.*/(.+)-([A-Z+a-z0-9]+)-r(\d+)-(decode|prompt)\.txt', f)
    label, arm, r, kind = m[1], m[2], int(m[3]), m[4]
    sec = None
    for l in open(f):
        c = [x.strip() for x in l.split('|')]
        if kind == 'decode' and len(c) > 4 and c[1].isdigit() and ';' in c[4]:
            steps[(label, 'step', c[1])].setdefault(arm, {})[r] = float(re.search(r', ([\d.]+);', c[4])[1])
        if kind == 'prompt' and len(c) > 5 and c[1] == '0' and ';' in c[5]:
            steps[(label, 'step', 'p512')].setdefault(arm, {})[r] = float(re.search(r', ([\d.]+);', c[5])[1])
        h = re.match(r'--- profile (?:batch (\d+)|mixed (\S+))', l)
        if h:
            sec = h[1] or 'p512'; continue
        k = re.match(r'\s+([\d.]+) ms\s+([\d.]+)%\s+(\d+)x\s+min\s+[\d.]+ us\s+(.*)$', l)
        if sec and k:
            key = (label, sec, k[4].strip())
            kern[key].setdefault(arm, {})[r] = 1000 * float(k[1]) / int(k[3])
            if arm == base: share[key] = max(share.get(key, 0), float(k[2]))
def rel(v):
    o = v.get(base, {})
    out = []
    for a in sorted(set(v) - {base}):
        rr = [100 * (v[a][i] / o[i] - 1) for i in o if i in v[a]]
        out.append(f'{a}:{st.median(rr):+.1f}[{min(rr):+.1f}..{max(rr):+.1f}]' if rr else f'{a}:-')
    return out
for key in sorted(steps):
    v = steps[key]
    if base in v: print(*key, f'{st.median(v[base].values()):.3f}ms', *rel(v))
print()
for key in sorted(kern):
    v = kern[key]
    if base not in v or (share.get(key, 0) < 1 and not (keep and keep.search(key[2]))): continue
    print(key[0], key[1], f'{st.median(v[base].values()):.1f}us', key[2][:90], '|', *rel(v))
