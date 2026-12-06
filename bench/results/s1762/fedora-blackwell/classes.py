# Step classes of a serving step profile (SHARPLIGHT_STEP_PROFILE CSV, plain or .gz): steps with 13-16 decode rows by prompt rows,
# median wall ms (start to next start), GPU ms and the share of recorded steps; usage: classes.py <steps.csv[.gz]>...
import csv, gzip, statistics as st, sys, collections
for f in sys.argv[1:]:
    rows = list(csv.DictReader((gzip.open if f.endswith('.gz') else open)(f, 'rt')))
    for i, r in enumerate(rows[:-1]):
        r['wall'] = float(rows[i + 1]['start_ms']) - float(r['start_ms'])
    b = collections.defaultdict(list)
    for r in rows[:-1]:
        d, p = int(r['decode_rows']), int(r['prompt_rows'])
        if 13 <= d <= 16 and r['wall'] < 1000:
            b['dec' if p == 0 else 'p<=32' if p <= 32 else 'p%d' % ((p + 15) // 16 * 16)].append(r)
    print(f)
    for k in sorted(b, key=lambda k: (k != 'dec', len(k), k)):
        v = b[k]
        if len(v) >= 5:
            print(f"  {k:6} n={len(v):4} wall {st.median(r['wall'] for r in v):6.2f} gpu {st.median(float(r['gpu_ms'] or 0) for r in v):6.2f} "
                  f"recorded {sum(int(r['recorded']) for r in v) / len(v):.2f}")
