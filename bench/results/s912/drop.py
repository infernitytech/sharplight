# drop.py <log> <file> <pid>: as soon as <log> has its first "table read-ahead" line (SHARPLIGHT_TABLE_READ_AHEAD_TRACE=1), drops <file> (the
# n-gram table's shard) from the page cache (POSIX_FADV_DONTNEED): the queued rows go before the gathers, as in a cgroup's reclaim wave.
import os, sys, time
log, path, pid = sys.argv[1], sys.argv[2], sys.argv[3]
while os.path.exists(f"/proc/{pid}"):
    with open(log, "rb") as f:
        if b"table read-ahead" in f.read():
            break
    time.sleep(0.001)
fd = os.open(path, os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
print(f"dropped {time.monotonic():.3f}", flush=True)
