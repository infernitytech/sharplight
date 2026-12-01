# #598: busy CPUs from /proc/stat.  busy.py snap  -> per-CPU (busy, total) jiffies as JSON;
# busy.py diff <snap file> <cpu list|-> -> busy CPUs (sum of busy fractions) since the snapshot outside the list ("-": all CPUs).
import json, sys


def snap():
    s = {}
    for line in open('/proc/stat'):
        if line.startswith('cpu') and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:]))
            idle = v[3] + v[4]
            s[int(f[0][3:])] = (sum(v) - idle, sum(v))
    return s


def cpus(spec):
    out = set()
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out.update(range(int(a), int(b or a) + 1))
    return out


if sys.argv[1] == 'snap':
    print(json.dumps(snap()))
else:
    a = {int(k): v for k, v in json.load(open(sys.argv[2])).items()}
    b = snap()
    skip = set() if sys.argv[3] == '-' else cpus(sys.argv[3])
    print(round(sum((b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in b if c not in skip), 2))
