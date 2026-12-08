# #1958: per-wave summary of a block trace (bench_fp8.cu TRACE=file from a kernel instrumented by mk_trace.py): blocks sorted by start, 170 per wave (RTX 5090).
import collections,sys
d=[(int(a),int(sm),float(s),float(e)) for a,sm,s,e in (l.split() for l in open(sys.argv[1]))]
dur=[e-s for _,_,s,e in d]; print('blocks',len(d),'dur min/avg/max %.1f %.1f %.1f'%(min(dur),sum(dur)/len(dur),max(dur)), 'end max %.1f'%max(e for *_,e in d))
d.sort(key=lambda x:x[2])
for w in range(0,(len(d)+169)//170):
    ws=d[w*170:(w+1)*170]
    print('wave',w,'n',len(ws),'start %.1f-%.1f end %.1f-%.1f dur avg %.1f'%(min(x[2] for x in ws),max(x[2] for x in ws),min(x[3] for x in ws),max(x[3] for x in ws),sum(x[3]-x[2] for x in ws)/len(ws)))
