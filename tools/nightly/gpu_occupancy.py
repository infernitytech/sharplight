"""GPU occupancy of a nightly run (#1686): how much of the night's GPU other processes held while a suite or a bisect probe ran.

The placement planner sizes a model against the GPU's *free* memory, and the nightly GPU is shared with agent sessions (a vLLM
serving benchmark takes ~90 % of a 96 GB card). A test that loads a 14 GiB model then fails with `InsufficientMemoryException ...
has no room` although it passes on an idle GPU (#1660, #1676, #1677). tools/nightly/run.py records the occupancy before and during
every suite and probe with this module and does not blame a merge for such a placement OOM taken while foreign processes held more
than --foreign-vram-percent of the GPU.

NVIDIA only (nvidia-smi); elsewhere (metal, cpu, no driver) every function returns None / no samples and run.py behaves as before.
"""

import os
import re
import subprocess
import threading
import time

# Messages of a GPU placement / device allocation failure (not host OOM: OutOfMemoryException is the managed heap).
PLACEMENT_OOM_MARKERS = ("InsufficientMemoryException", "has no room", "Model does not fit", "DeviceOutOfMemoryException",
                         "ErrorOutOfDeviceMemory", "ERROR_OUT_OF_DEVICE_MEMORY",
                         "CUDA_ERROR_OUT_OF_MEMORY", "cudaErrorMemoryAllocation",
                         # CudaApi.ErrorText of CUDA_ERROR_OUT_OF_MEMORY from any driver call, e.g. a context creation in a test's child
                         # process ("CUDA cuDevicePrimaryCtxRetain failed: out of memory (2)", #2161).
                         ": out of memory (2)")
DEFAULT_FOREIGN_PERCENT = 10.0


def run_text(command, timeout=60):
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True).stdout


def is_placement_oom(message):
    return any(marker in (message or "") for marker in PLACEMENT_OOM_MARKERS)


def process_tree(root_pid, query=run_text):
    """root_pid and its descendants (ps works the same on Linux and macOS); {root_pid} when ps fails."""
    try:
        listing = query(["ps", "-A", "-o", "pid=,ppid="], timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {root_pid}
    children = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 2 and all(f.isdigit() for f in fields):
            children.setdefault(int(fields[1]), []).append(int(fields[0]))
    tree, stack = set(), [root_pid]
    while stack:
        pid = stack.pop()
        if pid not in tree:
            tree.add(pid)
            stack.extend(children.get(pid, []))
    return tree


def mib(text):
    """nvidia-smi's '1234 MiB' / '1234' / '[N/A]' -> int MiB (0 when unknown)."""
    found = re.search(r"\d+", text or "")
    return int(found.group(0)) if found else 0


def sample(visible=None, own_pid=None, query=run_text):
    """One occupancy sample of the night's GPU(s) — those in CUDA_VISIBLE_DEVICES (indices or GPU-<uuid> prefixes), else all —
    or None without nvidia-smi:
      {"gpus": [{"index", "uuid", "used_mib", "total_mib", "foreign_mib"}], "foreign": [{"pid", "name", "mib", "gpu"}],
       "used_mib", "total_mib", "foreign_mib", "unlisted_mib", "foreign_percent", "time"}
    unlisted_mib: used memory no compute app accounts for (graphics clients — some Vulkan processes are not compute apps —,
    processes of another PID namespace, the driver's own reserve).
    Foreign processes are compute apps on those GPUs outside own_pid's process tree (default: this process). foreign_percent is the
    largest share of one GPU's memory that foreign processes held."""
    try:
        rows = [[f.strip() for f in line.split(",")] for line in query(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"]).splitlines()
            if line.strip()]
        apps = query(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [r for r in rows if len(r) >= 4]
    if visible is not None and visible.strip():
        wanted = [v.strip().lower() for v in visible.split(",") if v.strip()]
        rows = [r for r in rows if any(w == r[0] or (w.startswith("gpu-") and r[1].lower().startswith(w)) for w in wanted)]
    if not rows:
        return None
    gpus = {r[1].lower(): {"index": r[0], "uuid": r[1], "used_mib": mib(r[2]), "total_mib": mib(r[3]), "foreign_mib": 0,
                          "listed_mib": 0} for r in rows}
    ours = process_tree(own_pid or os.getpid(), query)
    foreign = []
    for line in apps.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 4 or fields[0].lower() not in gpus or not fields[1].isdigit():
            continue
        pid = int(fields[1])
        used = mib(fields[-1])
        gpus[fields[0].lower()]["listed_mib"] += used
        if pid in ours:
            continue
        foreign.append({"pid": pid, "name": ",".join(fields[2:-1]), "mib": used, "gpu": gpus[fields[0].lower()]["index"]})
        gpus[fields[0].lower()]["foreign_mib"] += used
    listed = list(gpus.values())
    return {"gpus": listed, "foreign": foreign, "used_mib": sum(g["used_mib"] for g in listed),
            "total_mib": sum(g["total_mib"] for g in listed), "foreign_mib": sum(g["foreign_mib"] for g in listed),
            "unlisted_mib": sum(max(0, g["used_mib"] - g["listed_mib"]) for g in listed),
            "foreign_percent": max(100.0 * g["foreign_mib"] / g["total_mib"] if g["total_mib"] else 0.0 for g in listed),
            "time": time.time()}


class Watch:
    """Samples the GPU before and every `interval` seconds while a suite or a probe runs (a background thread), keeping the first
    sample and the one with the most foreign memory. `with Watch(...) as watch: ...` then watch.summary()."""

    def __init__(self, visible=None, interval=30.0, sampler=None):
        self.sampler = sampler or (lambda: sample(visible))
        self.interval = interval
        self.before = None
        self.peak = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread = None

    def _take(self):
        current = self.sampler()
        if current is None:
            return
        self.samples += 1
        if self.before is None:
            # Nothing of the suite runs yet, so memory no compute app accounts for belongs to someone else too (a Vulkan client
            # nvidia-smi lists as a graphics app). Later samples can't tell it from the suite's own unlisted memory.
            unlisted = current.get("unlisted_mib", 0)
            if unlisted > 1024:
                total = current["total_mib"] or 1
                current = {**current, "foreign_mib": current["foreign_mib"] + unlisted,
                           "foreign_percent": max(current["foreign_percent"], 100.0 * (current["foreign_mib"] + unlisted) / total),
                           "foreign": current["foreign"] + [{"pid": 0, "name": "unlisted", "mib": unlisted, "gpu": "*"}]}
            self.before = current
        if self.peak is None or current["foreign_mib"] > self.peak["foreign_mib"]:
            self.peak = current

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._take()

    def __enter__(self):
        self._take()
        if self.before is not None and self.interval > 0:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=120)
        return False

    def summary(self):
        """None without samples, else {"before": {used_mib, total_mib}, "peak_foreign_mib", "peak_foreign_percent",
        "total_mib", "foreign": [...] (the peak sample's foreign processes), "samples"}."""
        if self.before is None:
            return None
        return {"used_before_mib": self.before["used_mib"], "total_mib": self.before["total_mib"],
                "foreign_before_mib": self.before["foreign_mib"], "peak_foreign_mib": self.peak["foreign_mib"],
                "peak_foreign_percent": round(self.peak["foreign_percent"], 1), "foreign": self.peak["foreign"],
                "samples": self.samples}


def shared(summary, percent=DEFAULT_FOREIGN_PERCENT):
    """True when foreign processes held more than percent of the GPU at some sample of the summary."""
    return bool(summary) and summary["peak_foreign_percent"] > percent


def describe(summary):
    """One line for report.md and the drafts: 'GPU 3.1 / 96.0 GiB used before; foreign peak 86.2 GiB (90 %): 4711 python3 (86.2 GiB)'."""
    if not summary:
        return "GPU occupancy unknown (no nvidia-smi)"
    gib = lambda m: f"{m / 1024:.1f}"  # noqa: E731
    processes = "; ".join((f"{p['pid']} {os.path.basename((p['name'].split() or ['?'])[0])}" if p["pid"] else "not a compute app")
                          + f" ({gib(p['mib'])} GiB)"
                          for p in sorted(summary["foreign"], key=lambda p: -p["mib"])[:5])
    return (f"GPU {gib(summary['used_before_mib'])} / {gib(summary['total_mib'])} GiB used before; foreign processes peak "
            f"{gib(summary['peak_foreign_mib'])} GiB ({summary['peak_foreign_percent']:.0f} %)"
            + (f": {processes}" if processes else "") + f" [{summary['samples']} samples]")


def wait_until_free(visible, percent, budget_seconds, poll_seconds=30.0, sampler=None, clock=time.monotonic, sleep=time.sleep,
                    note=print):
    """Waits until foreign processes hold at most percent of the GPU, at most budget_seconds; returns the seconds waited.
    Returns at once without nvidia-smi or when the budget is used up."""
    take = sampler or (lambda: sample(visible))
    started = clock()
    current = take()
    if current is None or current["foreign_percent"] <= percent:
        return 0.0
    note(f"GPU shared: foreign processes hold {current['foreign_percent']:.0f} % of the GPU; waiting up to "
         f"{budget_seconds / 60:.0f} min for it to free up")
    while clock() - started < budget_seconds:
        sleep(max(1.0, min(poll_seconds, budget_seconds - (clock() - started))))
        current = take()
        if current is None or current["foreign_percent"] <= percent:
            break
    waited = clock() - started
    note(f"GPU wait: {waited / 60:.1f} min, foreign processes now hold "
         f"{current['foreign_percent'] if current else 0:.0f} % of the GPU")
    return waited
