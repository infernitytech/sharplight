import re,sys,glob,collections
# per-kernel minima / means of onoff.sh profiles: cmp.py <tag> [dir]; columns on | off (min us / mean us, launches per run)
tag=sys.argv[1]
d={}
for mode in ['on','off']:
    agg=collections.defaultdict(list)
    for f in glob.glob(f'{sys.argv[2] if len(sys.argv) > 2 else "/tmp/ab835"}/{tag}-{mode}-*.txt'):
        for line in open(f):
            m=re.match(r'\s*([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+([\d.]+) us\s+(.*)',line)
            if m: agg[m.group(4).replace(' →block-split','')].append((float(m.group(3)),float(m.group(1))/int(m.group(2))*1000, int(m.group(2))))
    d[mode]=agg
keys=sorted(set(d['on'])|set(d['off']), key=lambda k: -max([x[1]*x[2] for x in d['off'].get(k,[(0,0,0)])]+[x[1]*x[2] for x in d['on'].get(k,[(0,0,0)])]))
ton=toff=0
for k in keys:
    a=d['on'].get(k); b=d['off'].get(k)
    fa=lambda v: f"{min(x[0] for x in v):7.1f}/{min(x[1] for x in v):7.1f} x{v[0][2]//3}" if v else " "*20
    if a: ton+=min(x[1] for x in a)*a[0][2]/3
    if b: toff+=min(x[1] for x in b)*b[0][2]/3
    print(f"{fa(a):>22} | {fa(b):>22}  {k[:90]}")
print('sum of per-kernel mean us per run: on', round(ton,1), 'off', round(toff,1))
