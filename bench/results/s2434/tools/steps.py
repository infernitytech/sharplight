import csv,sys,statistics as st
rows=list(csv.DictReader(open(sys.argv[1])))
# segment: phases separated by max active
seg=0; segs=[]; cur=[]; prevbig=False
for r in rows:
    big=int(r['active'])>1
    if big!=prevbig and cur: segs.append((prevbig,cur)); cur=[]
    prevbig=big; cur.append(r)
segs.append((prevbig,cur))
for i,(big,s) in enumerate(segs):
    d=[r for r in s if r['decode_rows']=='1' and r['prompt_rows']=='0']
    if not d: print(i,big,len(s),'no 1-row'); continue
    gaps=[]
    for a,b in zip(s,s[1:]):
        if a['decode_rows']=='1' and a['prompt_rows']=='0' and b['decode_rows']=='1' and b['prompt_rows']=='0':
            gaps.append(float(b['start_ms'])-float(a['start_ms']))
    f=lambda k: st.median(float(r[k]) for r in d)
    print(i,'big' if big else 'c1',len(s),'1row',len(d),'t0 %.0f'%float(s[0]['start_ms']),'interval p50 %.2f mean %.2f'%(st.median(gaps),st.mean(gaps)) if gaps else '', 'gpu %.2f run %.2f wait %.2f rec %.2f read %.2f proc %.3f admit %.3f sched %.3f'%(f('gpu_ms'),f('run_ms'),f('wait_ms'),f('record_ms'),f('read_ms'),f('process_ms'),f('admit_ms'),f('schedule_ms')), 'replayed',sum(r['replayed']=='1' for r in d),'gc',sum(float(r['gc_pause_ms']) for r in d))
