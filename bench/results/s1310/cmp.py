"""#1310: compares two raw f32 logit files (RMS difference, relative to the reference's RMS, max difference, top-5 ids)."""
import math
import struct
import sys


def load(path):
    data = open(path, "rb").read()
    return struct.unpack(f"{len(data) // 4}f", data)


a, b = load(sys.argv[1]), load(sys.argv[2])
d = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))
r = math.sqrt(sum(x * x for x in a) / len(a))
top = lambda v: sorted(range(len(v)), key=lambda i: -v[i])[:5]
print(f"rms diff {d:.4f} (rel {d / r:.4f}) max {max(abs(x - y) for x, y in zip(a, b)):.3f} top5 {top(a)} vs {top(b)}")
