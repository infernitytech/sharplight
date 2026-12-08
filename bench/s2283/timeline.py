#!/usr/bin/env python3
"""Memory timeline of one command on macOS (#2283): the machine's vm_stat counters and the command's footprint every 0.5 s.

usage: python3 tools/gpu_lock.py -- python3 bench/s2283/timeline.py <out.tsv> -- COMMAND [ARGS...]

Columns in MB: wired, compressor (occupied / stored), free, inactive, speculative, file-backed, anonymous; swapouts in pages since
boot; phys_footprint and resident size of COMMAND (proc_pid_rusage; `footprint` / `vmmap` hang for the agent account). The first row
is taken before COMMAND starts, the last two 1 s and 5 s after it exits. bench/s2236/mem_guard.py records only the peaks; this shows
when they happen (e.g. whether weights are compressed while they are uploaded)."""
import ctypes, re, subprocess, sys, time
PAGE = 16384
libc = ctypes.CDLL("/usr/lib/libproc.dylib")
out = open(sys.argv[1], "w")
cmd = sys.argv[sys.argv.index("--") + 1:]
def vm():
    s = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    g = lambda l: int(re.search(re.escape(l) + r":\s+(\d+)", s).group(1)) * PAGE >> 20
    return [g("Pages wired down"), g("Pages occupied by compressor"), g("Pages stored in compressor"), g("Pages free"), g("Pages inactive"), g("Pages speculative"), g("File-backed pages"), g("Anonymous pages"), g("Swapouts")]
def fp(pid):
    buf = (ctypes.c_uint64 * 64)()
    if libc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:
        return "?\t?"
    # rusage_info_v2: uuid[16], user, system, pkg_idle, interrupt, pageins, wired_size, resident_size, phys_footprint
    return "%d\t%d" % (buf[9] >> 20, buf[8] >> 20)
out.write("t\twired\tcomp_occ\tcomp_stored\tfree\tinactive\tspec\tfile\tanon\tswapouts\tfootprint\trss\n")
t0 = time.time()
row = lambda p: out.write("%.1f\t" % (time.time() - t0) + "\t".join(map(str, vm())) + "\t" + (fp(p) if p else "-\t-") + "\n")
row(0)
c = subprocess.Popen(cmd)
while c.poll() is None:
    row(c.pid); out.flush(); time.sleep(0.5)
time.sleep(1); row(0); time.sleep(4); row(0)
