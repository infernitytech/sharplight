#!/usr/bin/env python3
"""Runs one benchmark command on the 16 GB Mac mini and records what it did to the machine's memory (#2236).

usage: mem_guard.py <label> <mem.tsv> -- COMMAND [ARGS...]

Samples `vm_stat`, `vm.swapusage` and `kern.memorystatus_vm_pressure_level` every 0.25 s while COMMAND runs and appends one line to
mem.tsv: label, peak wired MB, peak compressor MB, lowest free MB (free + inactive + speculative), highest pressure level (1 normal,
2 warning, 4 critical), swap used before / after in MB, pages swapped out and paged out during the run, seconds, "killed" when the
guard stopped it. A run that swapped (swapouts > 0) or left the normal pressure level did not measure the engine alone.
Like bench/s1292/wired-guard.sh it SIGKILLs COMMAND's process group when wired memory passes WIRED_LIMIT_MB (14000): past ~15.9 GB
wired this machine ends in a kernel watchdog panic (#1294). Exits with COMMAND's code (137 when killed)."""
import os
import re
import signal
import subprocess
import sys
import time

PAGE = int(subprocess.run(["sysctl", "-n", "hw.pagesize"], capture_output=True, text=True).stdout)
FIELDS = {"wired": "Pages wired down", "compressor": "Pages occupied by compressor", "free": "Pages free",
          "inactive": "Pages inactive", "speculative": "Pages speculative", "swapouts": "Swapouts", "pageouts": "Pageouts"}


def sample():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    v = {}
    for key, label in FIELDS.items():
        m = re.search(re.escape(label) + r":\s+(\d+)", out)
        v[key] = int(m.group(1)) if m else 0
    return v


def sysctl(name):
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()


def swap_used_mb():
    m = re.search(r"used = ([\d.]+)M", sysctl("vm.swapusage"))
    return float(m.group(1)) if m else 0.0


def mb(pages):
    return pages * PAGE // (1 << 20)


def main():
    label, path = sys.argv[1:3]
    command = sys.argv[sys.argv.index("--") + 1:]
    limit = int(os.environ.get("WIRED_LIMIT_MB", "14000"))
    first = sample()
    swap0 = swap_used_mb()
    t0 = time.time()
    child = subprocess.Popen(command, start_new_session=True)
    peak_wired = peak_comp = level = 0
    low_free = 1 << 40
    killed = ""
    while child.poll() is None:
        s = sample()
        peak_wired = max(peak_wired, mb(s["wired"]))
        peak_comp = max(peak_comp, mb(s["compressor"]))
        low_free = min(low_free, mb(s["free"] + s["inactive"] + s["speculative"]))
        try:
            level = max(level, int(sysctl("kern.memorystatus_vm_pressure_level") or 0))
        except ValueError:
            pass
        if peak_wired > limit and not killed:
            killed = "killed"
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.25)
    last = sample()
    with open(path, "a") as f:
        f.write("\t".join(str(x) for x in (
            label, peak_wired, peak_comp, low_free, level, f"{swap0:.0f}", f"{swap_used_mb():.0f}",
            last["swapouts"] - first["swapouts"], last["pageouts"] - first["pageouts"], f"{time.time() - t0:.0f}", killed)) + "\n")
    sys.exit(137 if killed else child.returncode)


if __name__ == "__main__":
    main()
