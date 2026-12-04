# pressure.py <GiB> <s>[:<hold s>] <pid> [<log>]: after <s> seconds (counted from the first "table read-ahead" line of <log> when <s> starts
# with "ra", which needs SHARPLIGHT_TABLE_READ_AHEAD_TRACE=1) maps and touches <GiB> of anonymous memory, holds it <hold> seconds (default: while
# <pid> lives), then frees it. A wave of reclaim in the scope, like the expert cache's fill.
import mmap, os, sys, time
at, _, hold = sys.argv[2].partition(":")
if at.startswith("ra"):
    while os.path.exists(f"/proc/{sys.argv[3]}") and b"table read-ahead" not in open(sys.argv[4], "rb").read():
        time.sleep(0.01)
    at = at[2:]
time.sleep(float(at))
m = mmap.mmap(-1, int(float(sys.argv[1]) * 2**30))
for i in range(0, len(m), 4096):
    m[i] = 1
print(f"pressure on {time.monotonic():.3f}", flush=True)
end = time.monotonic() + float(hold) if hold else float("inf")
while os.path.exists(f"/proc/{sys.argv[3]}") and time.monotonic() < end:
    time.sleep(0.05)
m.close()
