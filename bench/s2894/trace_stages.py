"""#2894: summary of a bench/s2768_moe TRACE file (bench/s2894/ablation.cu stamps): launch span, block lifetime and the median time
from a block's start to its first copy wait, between the waits of stages 0-3 and from the last wait to the block's end (us)."""
import sys
rows=[list(map(int,l.split())) for l in open(sys.argv[1])]
t0=min(r[1] for r in rows); t1=max(r[2] for r in rows)
d=sorted((r[2]-r[1])/1e3 for r in rows)
print("span %.1f blocks %d dur med %.1f"%((t1-t0)/1e3,len(rows),d[len(d)//2]), end=" | ")
for name,a,b in [("s->w0",1,4),("w0-w1",4,5),("w1-w2",5,6),("w2-w3",6,7),("w3-end",7,2)]:
    v=sorted((r[b]-r[a])/1e3 for r in rows if r[a] and r[b])
    if v: print(name, "%.2f"%v[len(v)//2], end="  ")
print()
