"""issue #2415: summarizes bench/s2415/run.sh results (bench/results/s2415/raw/<tag>.{log,csv,steps.csv}).

Per run: mean / median wall ms and mean GPU ms of the timed steps (BatchBench --dump-steps), the conv1d and delta_rule time per call of the
20 profiled steps that follow them (still at the cap), the median SM clock and the mean board power over the samples above 250 W
(the sustained window), and the energy per step = mean power x mean wall ms. Usage: python3 bench/s2415/summary.py [raw dir]
"""

import csv
import re
import statistics
import sys
from pathlib import Path


def kernel_us(log: str, name: str) -> float:
    """Mean µs per call of the profile line whose kernel label starts with `name`."""
    for line in log.splitlines():
        m = re.match(r"\s*([\d.]+) ms\s+[\d.]+%\s+(\d+)x\s+min\s+[\d.]+ us\s+(\S+)", line)
        if m and m.group(3) == name:
            return float(m.group(1)) * 1000.0 / int(m.group(2))
    return float("nan")


def main() -> int:
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "bench/results/s2415/raw"
    rows = []
    for log_path in sorted(raw.glob("*.log")):
        tag = log_path.stem
        if not (raw / f"{tag}.csv").exists():
            continue  # still running
        steps = list(csv.reader(open(raw / f"{tag}.steps.csv")))
        wall = [float(s[3]) for s in steps]
        gpu = [float(s[4]) for s in steps]
        samples = [s for s in csv.DictReader(open(raw / f"{tag}.csv")) if float(s["power_w"]) > 250.0]
        power = statistics.mean(float(s["power_w"]) for s in samples)
        sm = statistics.median(float(s["sm_mhz"]) for s in samples)
        capped = sum(1 for s in samples if int(s["reasons"], 16) & 0x4) / len(samples)
        log = log_path.read_text()
        rows.append((tag, statistics.mean(wall), statistics.median(wall), statistics.mean(gpu), kernel_us(log, "conv1d"),
                     kernel_us(log, "delta_rule"), sm, power, capped, power * statistics.mean(wall) / 1000.0, len(wall)))
    print("| run | steps | wall ms mean / median | GPU ms mean | conv1d µs / call | delta_rule µs / call | SM MHz | W | capped | J / step |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for tag, wmean, wmed, gmean, conv, delta, sm, power, capped, joules, n in rows:
        print(f"| {tag} | {n} | {wmean:.2f} / {wmed:.2f} | {gmean:.2f} | {conv:.1f} | {delta:.1f} | {sm:.0f} | {power:.1f} | {capped:.0%} | {joules:.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
