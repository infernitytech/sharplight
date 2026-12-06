import csv,sys,collections
def parts(rows):
    # split on gaps > 2 s between steps (cells of different concurrency)
    out=[[]]; prev=None
    for r in rows:
        t=float(r["start_ms"])
        if prev is not None and t-prev>2000: out.append([])
        out[-1].append(r); prev=t
    return [p for p in out if len(p)>50]
for f in sys.argv[1:]:
    for i,rows in enumerate(parts(list(csv.DictReader(open(f))))):
        b=collections.defaultdict(lambda:[0,0.0,0,0]); tot=0
        for r in rows:
            d=int(r["decode_rows"]);p=int(r["prompt_rows"]); ms=float(r["gpu_ms"] or 0)
            key=("dec" if p==0 else "P%04d"%((p+d+127)//128*128))
            x=b[key];x[0]+=1;x[1]+=ms;x[2]+=d;x[3]+=p; tot+=ms
        print(f,"part",i, len(rows),"steps, gpu s",round(tot/1000,1), "decode rows/step", round(sum(int(r["decode_rows"]) for r in rows)/len(rows),2))
        for k,v in sorted(b.items()):
            print(f"  {k:6} n={v[0]:4} gpu_ms={v[1]/v[0]:7.1f} dec={v[2]/v[0]:5.1f} prompt={v[3]/v[0]:7.1f} share={v[1]/tot:.2f} stalled_gaps={v[2]}")
