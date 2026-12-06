import json,collections
rows=collections.OrderedDict()
for l in open('results.jsonl'):
    if l.startswith('done'): continue
    j=json.loads(l); r=j['r']
    m=r.get('model'); 
    if j['engine']=='ort-cpu': key=(m,r.get('precision'))
    else: key=tuple(m.split('-',2)[0:2]) and (m.rsplit('-',1)[0] if not m.endswith('qdq') and not m.endswith('dyn') else m.rsplit('-',2)[0], m.split('-',2)[2] if m.count('-')>=2 else '')
    b=r.get('batch'); mn=r.get('minMs'); md=r.get('medMs')
    rows.setdefault(key,{})[(j['engine'],b)]=(mn,md,r.get('parityOk',r.get('gateOk')),j['load'].split()[1])
for k,v in rows.items():
    out=[]
    for e in ['sharplight-acc0','sharplight-acc1','ort-cpu']:
        cells=[]
        for b in (1,8,32):
            c=v.get((e,b))
            cells.append('-' if not c or c[0] is None else f"{b*1000/c[0]:.1f}")
        out.append(' / '.join(cells))
    print(f"| {k[0]} {k[1]} | "+' | '.join(out)+' |')
