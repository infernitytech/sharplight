#!/usr/bin/env python3
# docs/benchmarks.md section 375 (#1099): share of decode expert accesses a tier of one bank (256 expert slots) covers on the section 331 4G trace, with any
# (layer, expert) in any slot ("unconstrained") and with each expert at its own place in its bank ("per position", what DeviceExpertTier does),
# chosen from all decode counts (oracle) or the first 16 tokens. Usage: position_replay.py <trace.txt>
import collections,sys
acc=[];g=None;cur=set()
for line in open(sys.argv[1]):
    p=line.rstrip("\n").split("\t")
    if p[0]!="A": continue
    ids={int(x) for x in p[3].split(",") if x}
    if p[1]!=g and g is not None:
        acc.append((g,cur)); cur=set()
    g=p[1]; cur|=ids
acc.append((g,cur))
dec=[(g,s) for g,s in acc if len(s)<=16]
pre=[(g,s) for g,s in acc if len(s)>16]
print("accesses",len(acc),"decode",len(dec),"prefill",len(pre))
E=256;slots=E
tot=sum(len(s) for _,s in dec)
def cover(tier): return sum(1 for g,s in dec for e in s if (g,e) in tier)/tot
for name,src in [("oracle(decode counts)",dec),("first 16 decode tokens",dec[:16*37])]:
    c=collections.Counter((g,e) for g,s in src for e in s)
    top=set(k for k,_ in c.most_common(slots))
    best={}
    for (g,e),n in c.items():
        if e not in best or n>best[e][1]: best[e]=(g,n)
    pos={(g,e) for e,(g,n) in best.items()}
    print(name, "unconstrained %.1f%%"%(100*cover(top)), "per position %.1f%%"%(100*cover(pos)))
