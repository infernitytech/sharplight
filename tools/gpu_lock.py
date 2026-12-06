#!/usr/bin/env python3
"""The machine-wide GPU lock of the Mac mini (#1898).

The Mac mini has one GPU for every agent slot. Its runner reserves it only for sessions whose issue requires a GPU, but Metal shows every
slot the GPU. A test suite running GPU work in another slot then slows a benchmark's small dependent launches 4-6x (#1861,
docs/benchmarks/1861.md). So on macOS every GPU user takes an exclusive flock on $SHARPLIGHT_SCRATCH/metal-gpu.lock and holds it while it
runs: the test suites when they open a GPU device (tests/Shared/GpuLock.cs), tools/affected-tests.py --run for its GPU runs, and anything
else through this wrapper:

usage: python3 tools/gpu_lock.py [--force] -- COMMAND [ARGS...]

  Waits for the lock (printing its holder), runs COMMAND with SHARPLIGHT_GPU_LOCK=held (so test processes below it do not wait for their
  parent), releases the lock when COMMAND exits and exits with its code. Wrap GPU benchmarks with it: bench tools (BatchBench, ...),
  bench scripts, PyTorch MPS / llama.cpp Metal references. --force runs on other systems too (elsewhere it runs COMMAND without a lock:
  GPUs are assigned per session there).

SHARPLIGHT_GPU_LOCK=0 switches the lock off; =held means a parent holds it. The OS releases a flock when its process dies, so a crash or a
kill leaves no stale lock.
"""
import contextlib
import fcntl
import os
import platform
import subprocess
import sys
import time

VARIABLE = "SHARPLIGHT_GPU_LOCK"


def lock_path():
    root = os.environ.get("SHARPLIGHT_SCRATCH") or os.environ.get("SHARPLIGHT_WORK") or "/tmp/sharplight"
    return os.path.join(os.path.abspath(root), "metal-gpu.lock")


def needed(force=False):
    """True when this process has to take the lock itself (macOS, not held by a parent, not switched off)."""
    return (force or platform.system() == "Darwin") and os.environ.get(VARIABLE) not in ("held", "0")


def _holder(path):
    try:
        with open(path + ".holder") as f:
            return f.read().strip() or "another process"
    except OSError:
        return "another process"


@contextlib.contextmanager
def hold(what="", force=False):
    """Holds the GPU lock for the block (when needed()) and yields the environment additions for child processes."""
    if not needed(force):
        yield {}
        return
    path = lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle = open(path, "a+")
    try:
        started = time.time()
        next_note = 0.0
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waited = time.time() - started
                if waited >= next_note:
                    print(f"gpu_lock: waiting for the machine's GPU lock ({path}, #1898), held by {_holder(path)}",
                          file=sys.stderr, flush=True)
                    next_note += 300
                time.sleep(1)
        if time.time() - started > 1:
            print(f"gpu_lock: got the GPU lock after {(time.time() - started) / 60:.1f} min", file=sys.stderr, flush=True)
        try:
            with open(path + ".holder", "w") as f:
                f.write(f"pid {os.getpid()} since {time.strftime('%H:%M:%S')}: {what or ' '.join(sys.argv)}\n")
        except OSError:
            pass
        yield {VARIABLE: "held"}
    finally:
        handle.close()  # releases the flock


def main(argv):
    force = False
    if argv[:1] == ["--force"]:
        force, argv = True, argv[1:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    with hold(" ".join(argv)[:200], force) as env:
        return subprocess.run(argv, env={**os.environ, **env}).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
