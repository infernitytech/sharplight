# Per-kernel medians of an nsys capture of prefetch_chain (sqlite export), then per arm (layers with / without a prefetch since the q / k / v
# matvec): attention, o_proj, q / k / v end -> o_proj start, gate+up, layer period (us).  usage: python3 split.py <capture.sqlite>
import sqlite3,sys,statistics,collections
c=sqlite3.connect(sys.argv[1])
rows=c.execute("select k.start,k.end,s.value,k.gridX,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName order by k.start").fetchall()
d=collections.defaultdict(list)
for i,r in enumerate(rows):
    key=(r[2][:40],r[3])
    d[key].append((r[1]-r[0])/1000)
for k,v in sorted(d.items(),key=lambda kv:-len(kv[1])):
    if len(v)>100: print('%-42s g%-5d n%6d med %.2f'%(k[0],k[1],len(v),statistics.median(v)))
# gap qkv end -> o_proj start
gaps=[];
for i,r in enumerate(rows):
    if r[3]==4608:
        j=i+1
        while j<len(rows) and not (rows[j][3]==1536 and '3072' in rows[j][2]): j+=1
        if j<len(rows): gaps.append((rows[j][0]-r[1])/1000)
print('qkv end -> o_proj start med %.2f'%statistics.median(gaps))
# per arm: o_proj duration and gap, att duration, layer period, split by whether a prefetch ran since the qkv matvec
res={0:collections.defaultdict(list),1:collections.defaultdict(list)}
last_qkv=None; pf=0
for i,r in enumerate(rows):
    if r[3]==4608: 
        if last_qkv is not None: res[pf]['period'].append((r[0]-last_qkv[0])/1000)
        last_qkv=r; pf=0
    elif 'prefetch' in r[2]: pf=1
    elif r[3]==1536 and '3072' in r[2] and last_qkv: res[pf]['o_proj'].append((r[1]-r[0])/1000); res[pf]['qkv->o_proj'].append((r[0]-last_qkv[1])/1000)
    elif 'att' in r[2]: res[pf]['att'].append((r[1]-r[0])/1000)
    elif r[3]==8192: res[pf]['gate_up'].append((r[1]-r[0])/1000)
for a in (0,1):
    print(['plain','prefetch'][a],'  '.join('%s %.2f'%(k,statistics.median(v)) for k,v in res[a].items() if v))
