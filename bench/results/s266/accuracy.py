# rank accuracy of next-layer predictions: for each single-row P line, share of ranks found in the next access of that group
import sys
acc={};last={}
def flush(g,s):
    p=last.pop(g,None)
    if p and len(s)<=16:
        for r,e in enumerate(p): 
            a=acc.setdefault(r,[0,0]);a[1]+=1;a[0]+=e in s
g=None;cur=set()
for l in open(sys.argv[1]):
    q=l.rstrip('\n').split('\t')
    if q[0]=='A':
        ids={int(x) for x in q[3].split(',') if x}
        if q[1]!=g:
            if g: flush(g,cur)
            g=q[1];cur=set()
        cur|=ids
    elif q[0]=='P':
        ids=[int(x) for x in q[3].split(',') if x]
        if len(ids)<=16:last[q[1]]=ids
print({r:round(a[0]/a[1],3) for r,a in sorted(acc.items())}, acc.get(0))
