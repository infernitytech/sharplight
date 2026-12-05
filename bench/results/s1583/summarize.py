import re, sys, glob, statistics as st
root = sys.argv[1]
rows = {}
for log in sorted(glob.glob(f"{root}/*-*-[0-9].log")):
    name = log.split('/')[-1][:-4]
    case, mode, i = name.split('-')
    rep = open(log[:-4] + '.report').read() if glob.glob(log[:-4] + '.report') else ''
    fa = re.search(r'first audio after ([0-9.]+) s', rep); aa = re.search(r'all audio after ([0-9.]+) s', rep)
    words = re.search(r'(\d+) of (\d+) words', rep)
    lines = open(log, errors='ignore').read().splitlines()
    # the measured answer: chunk lines after the last stream-setup line
    idx = max(i for i, l in enumerate(lines) if 'for a stream' in l)
    setup = lines[idx]
    chunks = [l for l in lines[idx:] if '[t2w-timing]' in l and 'chunk' in l]
    first = [l for l in chunks if 'first chunk' in l]
    nxt = [l for l in chunks if 'next chunk 50 frames' in l]
    wall = lambda l: float(re.search(r'frames: ([0-9.]+) ms', l).group(1))
    dev = lambda l: float(re.search(r'device ([0-9.]+) ms', l).group(1))
    def flowpart(l):
        m = re.search(r'(Flow|Estimator) (\d+)x \(\d+ seg\) wall ([0-9.]+) gpu ([0-9.]+) wait ([0-9.]+) ms \((\d+) queued', l)
        return int(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(6))
    sm = re.search(r'(read|stream:) ([0-9.]+) ms', setup)
    r = dict(fa=float(fa.group(1)) if fa else None, aa=float(aa.group(1)) if aa else None, words=words.group(0) if words else '?',
             first=wall(first[0]) if first else None, next=[wall(l) for l in nxt], dev=[dev(l) for l in nxt],
             flow=[flowpart(l) for l in nxt], setup=float(re.search(r'([0-9.]+) ms', setup.split(':',1)[1]).group(1)))
    rows.setdefault((case, mode), []).append(r)
def rng(v): 
    v=[x for x in v if x is not None]
    return f"{min(v):.2f}-{max(v):.2f}" if v else '-'
print("| case | mode | runs | first audio s | all audio s | stream setup ms | first chunk ms | later 50-frame chunks ms (mean) | their device ms (mean) | flow runs queued >2 ms / chunk | words |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for (case, mode), rs in sorted(rows.items()):
    nexts = [x for r in rs for x in r['next']]; devs = [x for r in rs for x in r['dev']]
    q = [f[3] for r in rs for f in r['flow']]; runs = [f[0] for r in rs for f in r['flow']]
    print(f"| {case} | {mode} | {len(rs)} | {rng([r['fa'] for r in rs])} | {rng([r['aa'] for r in rs])} | {rng([r['setup'] for r in rs]).replace('.00','')} | {rng([r['first'] for r in rs])} | {min(nexts):.0f}-{max(nexts):.0f} ({st.mean(nexts):.0f}) | {st.mean(devs):.0f} | {st.mean(q):.1f} of {runs[0]} | {', '.join(sorted(set(r['words'] for r in rs)))} |")
