"""#2871: per-passage character recall of sweep results against the passages decoded alone (g2parts.jsonl in the current directory).
usage: score_passages.py <sweep.jsonl> [rows of the first variant, default 104]   Rows from that index on are labelled "compact:"."""
import json,sys,re,collections,difflib
def norm(t): return re.sub(r"[^\wäöüß]","",t.lower())
def rec(a,o):
    if not a: return 1.0
    m=difflib.SequenceMatcher(None,a,o,autojunk=False); return sum(b.size for b in m.get_matching_blocks())/len(a)
parts={json.loads(l)['file']:json.loads(l)['text'] for l in open('g2parts.jsonl')}
rows=[json.loads(l) for l in open(sys.argv[1])]
half=int(sys.argv[2]) if len(sys.argv)>2 else 104
res=collections.defaultdict(list)
for i,r in enumerate(rows):
    key=('compact:' if i>=half else 'orig:')+r['config']; base=r['file'][:-4]
    A=norm(parts[base+'.A.wav']); B=norm(parts[base+'.B.wav']); o=norm(r['text'])
    ra=rec(A,o); rb=rec(B,o); res[key].append((ra,rb))
    if min(ra,rb)<0.75: print(f"{r['file']:26s} {key:20s} A {ra:.2f} B {rb:.2f} :: {r['text'][:120]}")
for k,v in res.items(): print(f"{k:20s} clips {len(v)} passages<0.75: {sum((a<.75)+(b<.75) for a,b in v)} mean {sum(a+b for a,b in v)/2/len(v):.3f}")
