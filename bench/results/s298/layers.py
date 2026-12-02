# usage: python3 layers.py <capture.sqlite>...   (nsys profile --cuda-graph-trace=node -t cuda ... OnnxBench phi35-mini-q4f16.json cuda;
# nsys export -t sqlite) -> per-layer medians of phi-3.5-mini q4f16 decode: o_proj, q / k / v end -> o_proj start, attention, down, layer
# period, and where the prefetch launch starts and ends relative to the q / k / v matvec and o_proj
import sqlite3, sys, statistics as st
m = lambda v: '%.2f' % (st.median(v) / 1000) if v else '-'
for f in sys.argv[1:]:
    c = sqlite3.connect(f)
    rows = list(c.execute('select s.value,k.gridX,k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start'))
    plain = [r for r in rows if r[0] != 'weight_prefetch']
    op, gap, att, down, per = [], [], [], [], []
    lastq = prevq = None
    for i, (n, x, s, e) in enumerate(plain):
        if n == 'matvec_sk_multi':
            if prevq is not None and s - prevq < 200000: per.append(s - prevq)
            prevq, lastq = s, e
        if n == 'main_0' and x == 32: att.append(e - s)
        if n == 'matvec_sk' and x == 1536:
            if i > 0 and plain[i - 1][0] == 'main_0' and plain[i - 1][1] == 32: op.append(e - s); gap.append(s - lastq)
            else: down.append(e - s)
    start, end, pf = [], [], None
    lastq = None
    for n, x, s, e in rows:
        if n == 'matvec_sk_multi': lastq = e
        if n == 'weight_prefetch' and lastq: pf = (s, e); start.append(s - lastq)
        if n == 'matvec_sk' and x == 1536 and pf and lastq and s - lastq < 10000 and pf[0] > lastq: end.append(pf[1] - s); pf = None
    print(f, 'o_proj', m(op), 'qkv end->o_proj start', m(gap), 'attention', m(att), 'down', m(down), 'layer period', m(per),
          '| qkv end->prefetch start', m(start), 'prefetch end-o_proj start', m(end))
