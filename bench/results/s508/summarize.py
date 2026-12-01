"""benchmarks §277: per-round tg medians and the change of new against old (median of the paired round ratios). usage: summarize.py <dir> [prefix a b]"""
import glob, re, statistics, sys
d = sys.argv[1]; pre, a, b = sys.argv[2:5] if len(sys.argv) > 4 else ("", "old", "new")
for label in ("fp8", "q8"):
    v = {}
    for f in glob.glob(f"{d}/{pre}{label}-*-r*.txt"):
        m = re.search(rf"{label}-(\w+)-r(\d+)\.txt", f)
        for k, tg in re.findall(r"k=(\d) .*?tg median ([\d.]+)", open(f).read()):
            v[m[1], int(k), int(m[2])] = float(tg)
    for k in sorted({x[1] for x in v}):
        rounds = sorted(x[2] for x in v if x[0] == a and x[1] == k)
        A = [v[a, k, r] for r in rounds]; B = [v[b, k, r] for r in rounds]
        print(f"{label} k={k} {a} {A} {b} {B}  medians {statistics.median(A):.1f} -> {statistics.median(B):.1f}  "
              f"paired {100 * (statistics.median(y / x for x, y in zip(A, B)) - 1):+.1f} % ({100 * (min(y / x for x, y in zip(A, B)) - 1):+.1f} .. {100 * (max(y / x for x, y in zip(A, B)) - 1):+.1f})")
