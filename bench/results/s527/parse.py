"""Summarizes one OnnxBench RESULT json (stdin) as a line: parity, rms, GPU / wall minima, concat launches of the profiled passes."""
import json
import re
import sys

arm, name = sys.argv[1], sys.argv[2]
t = sys.stdin.read().strip()
if not t:
    print(f"{name:40s} {arm:4s} no result")
    sys.exit()
d = json.loads(t)
prof = d.get("profile") or ""
cc = 0
for line in prof.splitlines():
    if "concat" in line:
        m = re.search(r"\s(\d+)x\s", line)
        cc += int(m.group(1)) if m else 0
print(f"{name:40s} {arm:4s} stage={d.get('stage')} parity={d.get('parityOk')} rms={d.get('worstRms')} gpuMin={d.get('gpuMinMs')} "
      f"min={d.get('minMs')} concatLaunches={cc}")
