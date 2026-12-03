import re,collections,sys
d=collections.OrderedDict()
for l in open(sys.argv[1]):
    m=re.match(r'(.*) xs=(\d): sustained ([\d.]+) us T=\d+ best ([\d.]+)',l)
    if m: d.setdefault((m[1],m[2]),[]).append((float(m[3]),float(m[4])))
for k in dict.fromkeys(k for k,_ in d):
    c=d.get((k,'2'))
    a=d[(k,'0')];b=d[(k,'1')]
    print(k, 'sus %s -> %s -> %s'%([x for x,_ in a],[x for x,_ in b],[x for x,_ in c] if c else ''), 'best %.1f -> %.1f'%(min(y for _,y in a),min(y for _,y in b)))
