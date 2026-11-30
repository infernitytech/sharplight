import subprocess,os,sys,re
d=sys.argv[1]; names=sys.argv[2].split(','); pasts=sys.argv[3].split(','); reps=int(sys.argv[4]) if len(sys.argv)>4 else 3
print("past "+" ".join(f"{n:>8}" for n in names),flush=True)
for p in pasts:
    best={n:[] for n in names}
    for r in range(reps):
        for n in (names if r%2==0 else names[::-1]):
            o=subprocess.run([f"./b{d}_{n}"],env={**os.environ,"PAST":p,"NOREF":"1"},capture_output=True,text=True).stdout
            best[n].append(float(re.search(r"\| ([\d.]+) ms",o).group(1)))
    b0=min(best[names[0]])
    print(f"{p:>5} "+" ".join(f"{min(best[n]):8.3f}" for n in names)+"   | "+" ".join(f"{(min(best[n])/b0-1)*100:+.1f}" for n in names)+f" | spread0 {max(best[names[0]])/b0-1:.3f}",flush=True)
