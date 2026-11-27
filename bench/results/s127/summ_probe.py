import re,collections,sys,statistics as st
d=collections.defaultdict(list); cur=None
for l in open(sys.argv[1]):
    m=re.match(r'=== (\w+) (\S+) (\w+) round',l)
    if m: cur=m.groups(); continue
    m=re.match(r'\| (\d+) \| [\d.]+ \| [\d /]+ \| [\d.]+ / [\d.]+, ([\d.]+);',l)
    if m and cur: d[(cur[1],cur[2],int(m.group(1)),cur[0])].append(float(m.group(2)))
vs=["none","all","dual","single"]
for k in sorted(set(x[:3] for x in d)):
    b=st.median(d[k+('none',)])
    print(*k, '  '.join(f'{v} {min(d[k+(v,)]):.2f}/{st.median(d[k+(v,)]):.2f} ({st.median(d[k+(v,)])/b-1:+.1%})' for v in vs if k+(v,) in d))
