import sqlite3, sys, statistics
db = sqlite3.connect(sys.argv[1])
rows = db.execute("""select k.start, k.end, s.value, k.gridX, k.gridY, k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k
  join StringIds s on s.id = k.shortName order by k.start""").fetchall()
cases = []; last = None
for st, en, name, gx, gy, gz in rows:
    if last is None or st - last > 20e6: cases.append([])
    last = en
    cases[-1].append((name, (gx, gy, gz), en - st))
for i, c in enumerate(cases):
    agg = {}
    for name, g, d in c:
        if name.startswith('delta_chunk'):
            agg.setdefault((name, g), []).append(d)
    if not agg: continue
    tot = sum(statistics.median(v) for v in agg.values())
    print(f"case {i}: " + "  ".join(f"{n[12:]}{g[0]}x{g[1]} {statistics.median(v)/1000:.0f}" for (n, g), v in sorted(agg.items())) + f"  sum {tot/1000:.0f} us")
