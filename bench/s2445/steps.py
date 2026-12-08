#!/usr/bin/env python3
"""#2445: decode steps of a SHARPLIGHT_MTL_CB_LOG=1 log beside a `gpu_power <ms> --states` log of the same run (both on the host's
uptime clock, ms). A decode run is a series of executions shorter than --max-ms (200) between prompt passes, without those far from its median.

Per decode run: one line per power sample that lies inside it with the sample's watts, active share and state residencies, and the
steps that ended in the sample's interval (count, mean / min / max GPU ms, mean host gap = previous completion to this commit, mean
GPU idle = previous GPU end to this GPU start). Then the run's summary.

usage: steps.py <cb log> <power log> [--max-ms 200] [--summary]"""
import re
import sys

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "s2435"))
from cb_passes import executions  # noqa: E402


def power(path):
    rows = []
    for line in open(path):
        m = re.match(r"([\d.]+) gpu ([\d.]+) active (\d+)%(.*?) \|", line)
        if m:
            states = {int(k): int(v) for k, v in re.findall(r"P(\d+)=(\d+)%", m.group(4))}
            rows.append((float(m.group(1)), float(m.group(2)), int(m.group(3)), states))
    return rows


def states_text(states):
    top = sorted(((v, k) for k, v in states.items() if v >= 3), reverse=True)
    return " ".join(f"P{k} {v}%" for v, k in top)


def mean_state(states):
    total = sum(states.values())
    return sum(k * v for k, v in states.items()) / total if total else 0.0


def main():
    limit = float(sys.argv[sys.argv.index("--max-ms") + 1]) if "--max-ms" in sys.argv else 200.0
    summary_only = "--summary" in sys.argv
    ex = executions(sys.argv[1])
    pw = power(sys.argv[2])
    runs, current = [], []
    for e in ex:
        if e["gpu"] < limit:
            current.append(e)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    for r, steps in enumerate(runs):
        if len(steps) < 8:
            continue
        # Other short executions around a run (the warm-up's step, a prompt's last rows) are not its steps.
        middle = sorted(s["gpu"] for s in steps)[len(steps) // 2]
        steps = [s for s in steps if 0.75 * middle <= s["gpu"] <= 1.5 * middle]
        t0, t1 = steps[0]["g0"], steps[-1]["g1"]
        inside = [(i, p) for i, p in enumerate(pw) if i > 0 and pw[i - 1][0] >= t0 and p[0] <= t1]
        if not summary_only:
            print(f"decode run {r}: {len(steps)} steps")
            print("   s after start     W  active  states                      | steps  GPU ms mean (min-max)   host gap  GPU idle")
            for i, p in inside:
                mine = [s for s in steps if pw[i - 1][0] < s["g1"] <= p[0]]
                tail = ""
                if mine:
                    g = [s["gpu"] for s in mine]
                    tail = (f"{len(mine):5d}  {sum(g) / len(g):6.2f} ({min(g):.2f}-{max(g):.2f})  {sum(s['host'] for s in mine) / len(mine):8.3f}"
                            f"  {sum(s['idle'] for s in mine) / len(mine):8.3f}")
                print(f"   {(p[0] - t0) / 1000:13.2f} {p[1]:5.1f} {p[2]:6d}%  {states_text(p[3]):27s} | {tail}")
        g = sorted(s["gpu"] for s in steps)
        body = steps[1:]
        wall = sum(s["wall"] for s in body) / len(body)
        watts = [p[1] for _, p in inside if 0 < p[1] < 60]   # a sample now and then reports 0 W and the next one twice the power
        state = [mean_state(p[3]) for _, p in inside]
        print(f"decode run {r}: {len(steps)} steps, GPU ms median {g[len(g) // 2]:.2f} (first {steps[0]['gpu']:.2f}, min {g[0]:.2f}, max {g[-1]:.2f}), "
              f"wall {wall:.2f} ms/step = {1000 / wall:.2f} tok/s, host gap {sum(s['host'] for s in body) / len(body):.3f} ms, "
              f"GPU idle {sum(s['idle'] for s in body) / len(body):.3f} ms"
              + (f", {sum(watts) / len(watts):.1f} W, state P{sum(state) / len(state):.1f}" if watts else ""))


if __name__ == "__main__":
    main()
