# Per-step layer period of an nsys capture (sqlite export, see timeline.py): mean distance between the q / k / v matvec_sk_multi launches.
# usage: python3 period.py <capture.sqlite>
import sqlite3,sys,statistics
c=sqlite3.connect(sys.argv[1])
rows=c.execute("select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.mangledName order by k.start").fetchall()
steps=[];cur=[rows[0]]
for r in rows[1:]:
    if r[0]-cur[-1][1]>50000: steps.append(cur);cur=[r]
    else: cur.append(r)
steps.append(cur)
steps=[s for s in steps if len(s)>200]
per=[];first=[];tail=[];span=[]
for st in steps:
    m=[r for r in st if 'matvec_sk_multi' in r[2]]
    per.append((m[-1][0]-m[0][0])/(len(m)-1)/1000); first.append((m[0][0]-st[0][0])/1000); tail.append((st[-1][1]-m[-1][0])/1000); span.append((st[-1][1]-st[0][0])/1000)
i=span.index(min(span))
print('%s: steps %d, min span %.1f us: start->first qkv %.1f, layer period %.2f (median over steps %.2f), last qkv->end %.1f; median start->first qkv %.1f'%(sys.argv[1],len(steps),span[i],first[i],per[i],statistics.median(per),tail[i],statistics.median(first)))
