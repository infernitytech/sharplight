# Paired per-sequence comparison of PplBench / bench/s1329/vllm_ppl.py logs (#1329, docs/benchmarks.md section 392): the mean
# difference of the sequences' mean NLLs against the first log, its standard error over the sequences, and the PPL ratio. Every
# sequence is a fresh 2,048-token context, so the sequences are independent samples; a PPL shift smaller than ~2 standard errors is
# rounding-level noise (hybrid DeltaNet models move each sequence's NLL by ~1.6 % with any rounding change).
# usage: python3 paired.py <reference log> <log> [<log> ...]
import re,sys,math
def load(p):
    return [float(m.group(1)) for m in re.finditer(r"sequence \d+: \d+ tokens, mean NLL ([0-9.]+)", open(p).read())]
base=load(sys.argv[1])
print(f"{sys.argv[1]}: n={len(base)} NLL {sum(base)/len(base):.5f}")
for p in sys.argv[2:]:
    o=load(p); d=[b-a for a,b in zip(base,o)]; n=len(d); m=sum(d)/n
    sd=math.sqrt(sum((x-m)**2 for x in d)/(n-1)); se=sd/math.sqrt(n)
    print(f"{p}: dNLL {m:+.5f} ± {se:.5f} (se)  -> PPL x{math.exp(m):.4f}  [±{(math.exp(se)-1)*100:.2f}%]; per-seq |d| mean {sum(abs(x) for x in d)/n:.4f}")
