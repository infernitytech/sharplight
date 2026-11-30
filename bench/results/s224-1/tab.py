# usage: tab.py sweep.txt : state + segpass + segfix, minimum over the rounds (us); rounds at idle clocks (prep far above the cell's minimum) drop out
import re, sys
cells, order = {}, []
for line in open(sys.argv[1]):
    m = re.match(r"seg (\S+) T=(\d+) \S+ (\S+) S=(\d) r\d (.*)", line)
    if not m:
        continue
    v = {k: float(x) for k, x in re.findall(r"(\w+)=([\d.]+)", m[5].split("|")[0])}
    key = (m[1], int(m[2]), m[3], int(m[4]))
    if key not in cells:
        order.append(key)
    total = (v["state"], v.get("segpass", 0), v.get("segfix", 0))
    cells[key] = min(cells.get(key, total), total, key=sum)
for mn, t, pl in dict.fromkeys(k[:3] for k in order):
    print(f"{mn:5} {t:5} {pl:5}", "  ".join(f"S={k[3]} {sum(cells[k]):6.0f} ({'+'.join(f'{x:.0f}' for x in cells[k])})" for k in order if k[:3] == (mn, t, pl)))
