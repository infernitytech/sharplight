#!/usr/bin/env python3
"""Starts the nightly run of one or more classes once the start window is open and the GPU is idle (#1360, docs/nightly-tests.md).

The board hands GPUs to agent sessions around the clock, so a timer can't just start tools/nightly/run.py at a fixed hour. This wrapper
(started by a systemd user timer, a launchd agent, or with --loop where neither exists) waits instead:

  1. for the start window (default 01:00-07:00 local time); once a night: a marker in the work folder stops a second start,
  2. for an idle GPU, polled every --poll seconds:
       nvidia  `nvidia-smi --query-compute-apps` lists no process on this machine's nightly GPU(s) for --idle-minutes (5) in a row;
       metal   no test process runs (pgrep: Sharplight.*.Tests, testhost, dotnet running them) and the AGXAccelerator's
               "Device Utilization %" (ioreg) is at most 5,
               for --idle-minutes in a row;
       none    (cpu class) no wait,
  3. pulls the clone it runs from (git pull --ff-only), then runs `nice -n 10 python3 tools/nightly/run.py --class <c> --upload
     --state-store` for each class in turn, under a memory cap (--memory-max-gb: the process tree's RSS; SIGTERM / SIGKILL above it).

If the GPU never stays idle long enough before the window closes, the night is skipped: logged in <workdir>/when-idle.log and noted in
the artifact store as nightly/skipped/<date>-<classes>-<host>.txt. A session that claims the GPU while the run is going shares it; the
nightly classes hold correctness tests only (benchmarks need SHARPLIGHT_BENCH), which tolerate that.

usage: python3 tools/nightly/when-idle.py --class cuda[,vulkan] [--window 01:00-07:00] [--idle-minutes 5] [--poll 30]
                                          [--gpu auto|nvidia|metal|none] [--memory-max-gb N] [--loop] [--now] [--probe] [--dry-run]
                                          [-- <extra run.py arguments>]
"""

import argparse
import datetime
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import store as artifact_store  # noqa: E402

GPU_OF_CLASS = {"cpu": "none", "cuda": "nvidia", "vulkan": "nvidia", "metal": "metal"}
METAL_BUSY_PERCENT = 5


def log(workdir, message):
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        with open(workdir / "when-idle.log", "a") as out:
            out.write(line + "\n")
    except OSError:
        pass


def parse_classes(values):
    classes = []
    for value in values:
        for name in re.split(r"[,:+]", value):
            name = name.strip()
            if not name:
                continue
            if name not in GPU_OF_CLASS:
                raise SystemExit(f"unknown class {name}")
            if name not in classes:
                classes.append(name)
    if not classes:
        raise SystemExit("no class given")
    return classes


def parse_window(text):
    match = re.fullmatch(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", text.strip())
    if not match:
        raise SystemExit(f"--window wants HH:MM-HH:MM, got {text}")
    h1, m1, h2, m2 = (int(g) for g in match.groups())
    return datetime.time(h1, m1), datetime.time(h2, m2)


def window_bounds(now, start, end):
    """(start, end) datetimes of the window that contains now, else of the next one. A window may cross midnight (22:00-06:00)."""
    for day in (now.date() - datetime.timedelta(days=1), now.date(), now.date() + datetime.timedelta(days=1)):
        opens = datetime.datetime.combine(day, start)
        closes = datetime.datetime.combine(day if end > start else day + datetime.timedelta(days=1), end)
        if now < closes:
            return opens, closes
    raise AssertionError("unreachable")


# --- GPU probes: (busy, reason) -------------------------------------------------------------------------------------------------

def run_text(command, timeout=60):
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True).stdout


def nvidia_gpus(visible, query=run_text):
    """UUIDs (lower case) of the GPUs the run uses: those in CUDA_VISIBLE_DEVICES (indices or GPU-<uuid> prefixes), else all."""
    rows = [[f.strip() for f in line.split(",")] for line in query(["nvidia-smi", "--query-gpu=index,uuid",
                                                                     "--format=csv,noheader"]).splitlines() if line.strip()]
    if visible is None or not visible.strip():
        return {uuid.lower() for _, uuid in rows}
    wanted = set()
    for entry in (v.strip().lower() for v in visible.split(",") if v.strip()):
        for index, uuid in rows:
            if entry == index or (entry.startswith("gpu-") and uuid.lower().startswith(entry)):
                wanted.add(uuid.lower())
    return wanted


def app_name(line):
    """process_name of a `gpu_uuid, pid, process_name, used_memory` row (the name, e.g. a browser's command line, may hold commas)."""
    fields = line.split(",")
    return ",".join(fields[2:-1]).strip() if len(fields) >= 4 else ""


def nvidia_probe(visible=None, query=run_text, ignore=None):
    """ignore: a regex (re.search on the process name) of compute apps that never count as busy, e.g. a desktop's compositor and
    browser GPU processes on a workstation (SHARPLIGHT_NIGHTLY_IGNORE_APPS, #1365)."""
    try:
        gpus = nvidia_gpus(visible, query)
        apps = query(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"])
    except (OSError, subprocess.SubprocessError) as error:
        return True, f"nvidia-smi failed ({error})"
    pattern = re.compile(ignore) if ignore else None
    busy = [line.strip() for line in apps.splitlines()
            if line.strip() and line.split(",")[0].strip().lower() in gpus
            and not (pattern and pattern.search(app_name(line)))]
    return (True, "compute apps: " + "; ".join(busy)) if busy else (False, "no compute apps")


def pgrep_tests():
    """pid + command line of candidate test processes (macOS pgrep -fl prints the full command line; arguments that hold newlines
    continue on lines of their own). Exit 1 = no match: no check. is_test_process picks the real ones."""
    return subprocess.run(["pgrep", "-fl", "Tests|testhost"], capture_output=True, text=True, timeout=30).stdout


TEST_EXECUTABLE = re.compile(r"(^|/)(Sharplight\.[\w.]+\.Tests|testhost)(\.dll|\.exe)?$")
DOTNET_TEST_ARGUMENT = re.compile(r"(^|/)(Sharplight\.[\w.]+\.Tests|testhost)(\.dll|\.csproj)?/?$")


def is_test_process(command):
    """True for a test process: the xunit v3 apphost (Sharplight.<X>.Tests) or testhost itself, or dotnet running one (`dotnet run
    --project tests/Sharplight.Metal.Tests`, `dotnet Sharplight.Metal.Tests.dll`, `dotnet exec .../testhost.dll`, `dotnet test`).
    Only the executable and dotnet's arguments count, not any text in the command line: an agent session (`claude -p <prompt>`)
    carries test names in its prompt (#1366)."""
    words = command.split()
    # The executable: words[0], or a few words joined when an absolute path holds spaces ("/Users/x/Library/Application Support/
    # dotnetup/dotnet/dotnet run ..."); never past the first option.
    longest = min(len(words), 4) if words and words[0].startswith("/") else min(len(words), 1)
    for end in range(1, longest + 1):
        if end > 1 and words[end - 1].startswith("-"):
            break
        executable = " ".join(words[:end])
        if TEST_EXECUTABLE.search(executable):
            return True
        if re.search(r"(^|/)dotnet$", executable):
            arguments = words[end:]
            return (arguments[:1] in (["test"], ["vstest"])) or any(DOTNET_TEST_ARGUMENT.search(w) for w in arguments)
    return False


def metal_probe(query=run_text, own_pid=None, pgrep=pgrep_tests):
    own_pid = own_pid or os.getpid()
    try:
        listing = pgrep()
    except (OSError, subprocess.SubprocessError) as error:
        return True, f"pgrep failed ({error})"
    tests = []
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        if pid.isdigit() and int(pid) != own_pid and is_test_process(command):
            tests.append(line.strip()[:160])
    if tests:
        return True, "test processes: " + "; ".join(tests)
    try:
        ioreg = query(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"])
    except (OSError, subprocess.SubprocessError) as error:
        return True, f"ioreg failed ({error})"
    found = re.findall(r'"Device Utilization %"\s*=\s*(\d+)', ioreg)
    if not found:
        return True, "ioreg shows no AGXAccelerator Device Utilization"
    utilization = max(int(v) for v in found)
    if utilization > METAL_BUSY_PERCENT:
        return True, f"GPU utilization {utilization} %"
    return False, f"GPU utilization {utilization} %"


def probe_for(kind):
    if kind == "nvidia":
        return lambda: nvidia_probe(os.environ.get("CUDA_VISIBLE_DEVICES"), ignore=os.environ.get("SHARPLIGHT_NIGHTLY_IGNORE_APPS"))
    if kind == "metal":
        return metal_probe
    return lambda: (False, "no GPU to wait for")


def wait_for_idle(probe, deadline, idle_seconds, poll_seconds, clock=datetime.datetime.now, sleep=time.sleep, note=print):
    """True once probe() reported idle for idle_seconds in a row before deadline; False when the deadline passes first."""
    idle_since = None
    last_reason = None
    while True:
        now = clock()
        busy, reason = probe()
        if busy:
            idle_since = None
            if reason != last_reason:
                note(f"busy: {reason}")
        elif idle_since is None:
            idle_since = now
            note(f"idle: {reason}")
        last_reason = reason
        if idle_since is not None and (now - idle_since).total_seconds() >= idle_seconds:
            return True
        if now >= deadline:
            return False
        sleep(max(1.0, min(poll_seconds, (deadline - now).total_seconds())))


# --- the run ------------------------------------------------------------------------------------------------------------------

def tree_rss_kb(root_pid):
    """Summed RSS (KiB) of root_pid and its descendants (ps works the same on Linux and macOS)."""
    try:
        listing = run_text(["ps", "-A", "-o", "pid=,ppid=,rss="], timeout=30)
    except (OSError, subprocess.SubprocessError):
        return 0
    children, rss = {}, {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 3 and all(f.isdigit() for f in fields):
            pid, ppid, kb = (int(f) for f in fields)
            children.setdefault(ppid, []).append(pid)
            rss[pid] = kb
    total, stack, seen = 0, [root_pid], set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += rss.get(pid, 0)
        stack.extend(children.get(pid, []))
    return total


def run_capped(command, cwd, memory_max_gb, note, check_seconds=15):
    """Runs command in a process group of its own; kills the group when its RSS passes memory_max_gb (0 = no cap)."""
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    limit_kb = memory_max_gb * 1024 * 1024
    while True:
        try:
            return process.wait(timeout=check_seconds)
        except subprocess.TimeoutExpired:
            pass
        if limit_kb and tree_rss_kb(process.pid) > limit_kb:
            note(f"memory cap: the run's processes passed {memory_max_gb} GB RSS, stopping it")
            for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    return process.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    continue
            return process.wait()


def update_clone(repo, note):
    """git pull --ff-only; a clone installed from an issue branch moves to main once main contains that branch."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)

    fetched = git("fetch", "-q", "origin")
    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if fetched.returncode == 0 and branch not in ("main", "HEAD") and \
            git("merge-base", "--is-ancestor", "HEAD", "origin/main").returncode == 0:
        switched = git("checkout", "-q", "main")
        note(f"clone: {branch} is in origin/main, switched to main" if switched.returncode == 0
             else f"clone: switching {branch} to main failed: {switched.stderr.strip()}")
    done = git("pull", "-q", "--ff-only")
    if done.returncode != 0:
        note(f"git pull failed (running the checked-out scripts): {done.stderr.strip()}")


def run_classes(classes, repo, extra, memory_max_gb, note, dry_run=False, pull=True):
    if pull and not dry_run:
        update_clone(repo, note)
    codes = {}
    for name in classes:
        command = ["nice", "-n", "10", sys.executable, str(repo / "tools/nightly/run.py"), "--class", name, "--upload",
                   "--state-store", *extra]
        note("start: " + " ".join(command))
        if dry_run:
            codes[name] = 0
            continue
        started = time.time()
        codes[name] = run_capped(command, repo, memory_max_gb, note)
        note(f"done: {name} exit {codes[name]} after {(time.time() - started) / 60:.0f} min "
             "(1 = new failures or a build failure, see the run's report.md)")
    return codes


def night_once(options, classes, kind, workdir, host, clock=datetime.datetime.now, sleep=time.sleep):
    """One night: returns 'ran', 'skipped', 'done-before' or 'outside'."""
    note = lambda message: log(workdir, message)  # noqa: E731
    label = "-".join(classes)
    start, end = parse_window(options.window)
    now = clock()
    opens, closes = window_bounds(now, start, end)
    if options.now:
        opens, closes = now, now + datetime.timedelta(hours=6)
    elif now < opens:
        if not options.loop:
            note(f"outside the start window {options.window} (opens {opens:%Y-%m-%d %H:%M}); nothing to do")
            return "outside"
        note(f"sleeping until the start window opens at {opens:%Y-%m-%d %H:%M}")
        sleep((opens - now).total_seconds())
    night = opens.date().isoformat()
    marker = workdir / f"started-{night}-{label}"
    if marker.exists() and not options.now:
        note(f"{label}: already started this night ({marker}); nothing to do")
        return "done-before"
    note(f"{label}: waiting for an idle GPU ({kind}, {options.idle_minutes} min in a row) until {closes:%H:%M}")
    if not wait_for_idle(probe_for(kind), closes, options.idle_minutes * 60, options.poll, clock=clock, sleep=sleep, note=note):
        note(f"{label}: SKIPPED the night of {night}: the GPU was never idle for {options.idle_minutes} min before {closes:%H:%M}")
        if not options.dry_run:
            text = workdir / f"skipped-{night}-{label}.txt"
            text.write_text(f"{host}: the nightly {label} run of {night} did not start; the GPU was never idle for "
                            f"{options.idle_minutes} min in the window {options.window}. See when-idle.log.\n")
            artifact_store.open_store().put(text, f"nightly/skipped/{night}-{label}-{host}.txt",
                                            f"nightly {label} on {host}: skipped, GPU busy all night")
        return "skipped"
    if not options.dry_run:
        marker.write_text(clock().isoformat() + "\n")
    run_classes(classes, options.repo, options.extra, options.memory_max_gb, note, dry_run=options.dry_run, pull=not options.no_pull)
    return "ran"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--class", dest="classes", action="append", required=True,
                        help="cpu, cuda, vulkan, metal; several as cuda,vulkan (or cuda:vulkan, a systemd instance name) run in turn")
    parser.add_argument("--window", default=os.environ.get("SHARPLIGHT_NIGHTLY_WINDOW", "01:00-07:00"),
                        help="local start window HH:MM-HH:MM (a run that started goes on past its end)")
    parser.add_argument("--idle-minutes", type=float, default=5)
    parser.add_argument("--poll", type=float, default=30, help="seconds between GPU probes")
    parser.add_argument("--gpu", choices=("auto", "nvidia", "metal", "none"), default="auto")
    parser.add_argument("--memory-max-gb", type=float, default=float(os.environ.get("SHARPLIGHT_NIGHTLY_MEMORY_MAX_GB") or 0),
                        help="kill the run when its processes' RSS passes this (0 = no cap; systemd units cap with MemoryMax too)")
    parser.add_argument("--workdir", type=Path, help="log and markers (default $SHARPLIGHT_SCRATCH/nightly)")
    parser.add_argument("--repo", type=Path, default=REPO, help="the clone to pull and run (default: the one holding this script)")
    parser.add_argument("--loop", action="store_true", help="run every night (hosts without systemd / launchd)")
    parser.add_argument("--now", action="store_true", help="start now (waiting up to 6 h for an idle GPU), ignoring the window and the once-a-night marker (a manual baseline)")
    parser.add_argument("--no-pull", action="store_true")
    parser.add_argument("--probe", action="store_true", help="print whether the GPU is busy now and exit (0 idle, 1 busy)")
    parser.add_argument("--dry-run", action="store_true", help="wait as configured, then print the run.py commands instead of running them")
    parser.add_argument("extra", nargs="*", help="after --: passed to run.py")
    options = parser.parse_args(argv)

    classes = parse_classes(options.classes)
    kinds = {GPU_OF_CLASS[c] for c in classes} - {"none"}
    if options.gpu != "auto":
        kind = options.gpu
    elif len(kinds) > 1:
        raise SystemExit(f"classes {classes} need different GPUs; start one wrapper per GPU kind")
    else:
        kind = next(iter(kinds), "none")
    if options.probe:
        busy, reason = probe_for(kind)()
        print(f"{'busy' if busy else 'idle'}: {reason}")
        return 1 if busy else 0

    scratch = Path(os.environ.get("SHARPLIGHT_SCRATCH") or "/tmp/sharplight")
    workdir = options.workdir or scratch / "nightly"
    host = platform.node().split(".")[0]
    while True:
        result = night_once(options, classes, kind, workdir, host)
        if not options.loop or options.now:
            return 0
        pause = loop_pause(datetime.datetime.now(), *parse_window(options.window))
        if pause:
            log(workdir, f"{result}: sleeping {pause / 3600:.1f} h until this night's window closes")
            time.sleep(pause)


def loop_pause(now, start, end):
    """Seconds --loop sleeps after a night: to the end of the window when now still lies inside it (a skipped night, a short run),
    else none (night_once sleeps until the next window opens)."""
    opens, closes = window_bounds(now, start, end)
    return (closes - now).total_seconds() + 60 if opens <= now else 0


if __name__ == "__main__":
    sys.exit(main())
