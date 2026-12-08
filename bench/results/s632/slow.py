# issue #632: per measurement of a --dump-steps CSV, the steps slower than 1.5x the median and the mean of the first 5 / last 20 wall ms.
import csv, sys, statistics
for path in sys.argv[1:]:
    rows = {}
    for b, mode, i, wall, gpu in csv.reader(open(path)):
        rows.setdefault((b, mode), []).append(float(wall))
    print(path)
    for (b, mode), w in rows.items():
        med = statistics.median(w)
        slow = [i for i, x in enumerate(w) if x > 1.5 * med]
        print(f"  batch {b:>3} {mode:<8} median {med:6.2f} first5 {statistics.mean(w[:5]):6.2f} last20 {statistics.mean(w[-20:]):6.2f} slow steps {len(slow):2d} {slow[:8]}")
