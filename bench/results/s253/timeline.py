# Prints one decode step of an nsys capture (nsys profile --cuda-graph-trace=node -t cuda ...; nsys export -t sqlite): kernel start / duration (us) / stream / grid.
# (copy of ../s231/timeline.py counting steps of more than 200 kernels: #476 has fewer than 300)
# usage: python3 timeline.py <capture.sqlite> [kernels]
import sqlite3,sys
c=sqlite3.connect(sys.argv[1])
rows=c.execute("select k.start,k.end,s.value,k.streamId,k.gridX,k.blockX from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.mangledName order by k.start").fetchall()
steps=[];cur=[rows[0]]
for r in rows[1:]:
    if r[0]-cur[-1][1]>50000: steps.append(cur);cur=[r]
    else: cur.append(r)
steps.append(cur)
spans=sorted((s[-1][1]-s[0][0])/1000 for s in steps if len(s)>200)
print('steps',len(spans),'min span us %.1f median %.1f'%(spans[0],spans[len(spans)//2]), 'kernels/step', len(steps[-2]))
st=steps[-2]
idx=[i for i,r in enumerate(st) if 'matvec_sk_multi' in r[2]]
i0=idx[5]; t0=st[i0][0]
for r in st[i0:i0+int(sys.argv[2]) if len(sys.argv)>2 else i0+12]:
    print('%8.2f %7.2f %-20s s%d g%d b%d'%((r[0]-t0)/1000,(r[1]-r[0])/1000,r[2][:20],r[3],r[4],r[5]))
print('first kernels'); t0=st[0][0]
for r in st[:12]:
    print('%8.2f %7.2f %-20s s%d g%d b%d'%((r[0]-t0)/1000,(r[1]-r[0])/1000,r[2][:20],r[3],r[4],r[5]))
