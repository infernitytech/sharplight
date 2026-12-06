import re,sys,glob,collections
import os; O=os.path.dirname(os.path.abspath(__file__))+'/'
tags=sorted({re.sub(r'\.split\d\.p\d\.txt$','',f.split('/')[-1]) for f in glob.glob(O+'*.split?.p?.txt')})
for t in tags:
    res=collections.OrderedDict()
    for v in (1,0):
        for p in (1,2):
            try: L=open(f'{O}{t}.split{v}.p{p}.txt').read().splitlines()
            except: continue
            i=0
            for l in L:
                m=re.match(r'\| (\d+) \| (\d+) \(\d+\) \|.*?\|.*?\| [\d.]+ / [\d.]+, ([\d.]+);',l)
                if m:
                    key=(i,f'{m[1]}+{m[2]}'); i+=1
                    res.setdefault(key,{}).setdefault(v,[]).append(float(m[3]))
    print('##',t)
    print('| step | split on (p1, p2) | off (p1, p2) |')
    for (i,k),d in res.items():
        print(f"| {k} | {' / '.join(map(str,d.get(1,[])))} | {' / '.join(map(str,d.get(0,[])))} |")
