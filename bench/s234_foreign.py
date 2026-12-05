# usage: foreign.py <pmon file>: the summed sm% of all processes other than the measured engine, averaged over the seconds in
# which the engine itself uses >= 30 % (all seconds when it never does); prints mean, max, seconds
import sys
eng = ('sharplight', 'VLLM', 'vllm', 'python', 'llama-server')
def isz(name): return any(name.startswith(e) for e in eng) and not name.startswith('sharplight-s')
secs = []; cur = {}; seen = set()
for l in open(sys.argv[1]):
    if l.startswith('#'): continue
    t = l.split()
    if len(t) < 10: continue
    if t[1] in seen: secs.append(cur); cur = {}; seen = set()
    seen.add(t[1]); sm = 0 if t[3] == '-' else int(t[3])
    k = 'e' if isz(t[9]) else 'f'
    cur[k] = cur.get(k, 0) + sm
secs.append(cur)
busy = [s for s in secs if s.get('e', 0) >= 30] or secs
f = [s.get('f', 0) for s in busy]
print(f"{sum(f)/len(f):.1f} {max(f)} {len(f)}")
