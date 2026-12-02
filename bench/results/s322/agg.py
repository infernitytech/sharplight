import re,sys,collections
# Sums the prefill rows of two SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=5000 logs per label (layer numbers folded) and lists the biggest moves.
def load(f):
    d=collections.Counter(); on=False
    for l in open(f):
        if l.startswith('--- prefill'): on=True; continue
        if l.startswith('---'): on=False
        if not on: continue
        m=re.match(r'\s*([\d.]+) ms\s+[\d.]+%\s+\d+x\s+min\s+[\d.]+ us\s+(.*)',l)
        if m:
            k=re.sub(r'layers\.\d+\.','L.',m.group(2)); k=re.sub(r'blk\.\d+\.','L.',k)
            d[k]+=float(m.group(1))
    return d
a,b=load(sys.argv[1]),load(sys.argv[2])
keys=sorted(set(a)|set(b),key=lambda k:-(b[k]-a[k]))
print(f"total {sum(a.values()):.2f} {sum(b.values()):.2f}")
for k in keys[:15]+keys[-5:]: print(f"{a[k]:8.2f} {b[k]:8.2f} {b[k]-a[k]:+7.2f}  {k}")
