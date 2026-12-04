#!/usr/bin/env python3
"""Runs a test command and repeats why it failed as a GitHub annotation when it exits non-zero (#392).

tools/xunit-annotations.py reports failed tests from the result XML, but an xUnit v3 process can exit 1 with every test passed:
the runner returns 1 when it caught an exception of its own (it prints "ExceptionType: message" to the console only), and a
process killed by a signal or a crashed runtime leaves no failed test behind either (macos.yml run 46283596035: "Vulkan suite,
core" exited 1 with "total 814, passed 813, failed 0, skipped 1"). Job logs need a token, check-run annotations do not, so on a
non-zero exit this prints one ::error (title "xunit-exit NAME") with the exit code, the console's suspicious lines (exceptions,
fatal errors, crashes, long-running tests) and its last lines; bench/arm64/read_ci_results.py --tests reads it. The console
output is passed through unchanged and the command's exit code is returned (128 + N for signal N, like a shell).

A step that passes but has tests over the -longRunning limit prints one ::notice (title "xunit-slow NAME") with xUnit's
"[Long Running Test] 'name', Elapsed: hh:mm:ss" lines (#393: the MoltenVK core suite took 3389 to 3926 s instead of 1954 s, and
green steps left nothing readable to say which test).

Sharplight.Vulkan.Tests prints "Device teardown after the last test: N s" when disposing its open devices took over 1 s
(`DeviceTeardown`, #576); that line is repeated as one ::notice (title "device-teardown NAME") whatever the exit code, so the
teardown time on MoltenVK is readable without a token (#578).

It also prints "Vulkan pipelines: N created in ..." (`PipelineStatistics`: pipeline creation, pipeline cache seeds and saves), repeated
as one ::notice (title "vulkan-pipelines NAME") when a pipeline was created (#581).

--timeout MINUTES stops the test command and its child processes after that time, prints the ::error (long-running tests and last lines included) and
exits with 124. Set it a few minutes below the step's timeout-minutes: that timeout signals the shell around this script. Two suites
it stopped in macos.yml run 46478640295 left no annotation, and the kernel cache save after one of them failed in tar (#551; a test
process that still wrote to the cache is the likely cause). A SIGINT or SIGTERM that does arrive here stops the command the same way.

Whatever the exit code, one ::notice (title "xunit-trace NAME") gives the order in which things went wrong and the process's memory
(#580: MoltenVK core run 46533017556 ended with 247 failed tests, pipeline creation "Compute pipeline compile failed (Error code 2)"
and device losses, and neither the tail nor the failures annotation, which lists failures by class, showed what failed first or the
driver's text after the error line): the first failed tests with their first message line and the minute they failed, the first
line of each kind of driver error ("[mvk-error] ...", "VK_ERROR_...") with the lines printed after it, and the test process's
resident memory (with its child processes, so the test host under `dotnet run` counts; peak, every 10 minutes with macOS's used swap, at the first failure and the first driver error; `ps`).

Metal's "[mtl] fallback N, segment S: ... pipeline of KERNEL:ENTRY ..." lines (MetalDevice.Compile: a pipeline Metal would not build,
the segment compiled again on the portable SIMT kernels, so every test still passes) are repeated as one ::warning (title
"mtl-fallback NAME") with their count and the first lines, whatever the exit code (#893: gemm_sg's new tiles on the M1 VM).
Failures a test injects on purpose (MetalDevice.InvalidSourceFor) print "[mtl] injected fallback N, ..." and are not repeated (#1389).

usage: xunit-run.py [--timeout MINUTES] NAME COMMAND [ARG ...]
"""

import collections
import os
import re
import signal
import subprocess
import sys
import threading
import time

TAIL_LINES = 25
SUSPICIOUS_LINES = 25
LINE_CHARS = 300
ANNOTATION_CHARS = 4000
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# xUnit's own console lines for failed tests ("[FAIL]" and their stack traces) are in the xunit-failures annotation already.
LONG_RUNNING = re.compile(r"\[Long Running Test\]", re.IGNORECASE)
TEARDOWN = re.compile(r"Device teardown after the last test: [0-9.]+ s")
PIPELINES = re.compile(r"Vulkan pipelines: [1-9][0-9]* created in ")
MTL_FALLBACK = re.compile(r"\[mtl\] fallback [0-9]+")
MTL_FALLBACK_LINES = 8
SUSPICIOUS = re.compile(r"exception|fatal|catastrophic|unhandled|abort|segmentation|crash|long running test|error", re.IGNORECASE)
# Driver errors (MoltenVK logs "[mvk-error] VK_ERROR_X: message", the message's own lines follow) and the lines kept after them.
DRIVER_ERROR = re.compile(r"\[mvk-error\]|VK_ERROR_[A-Z_]+")
DRIVER_ERROR_KINDS = 4
DRIVER_ERROR_CONTEXT = 8
FIRST_FAILURES = 12
FAIL_LINE = re.compile(r"^\s*(\S.*?)\s+\[FAIL\]\s*$")
MEMORY_SAMPLE_SECONDS = 15
MEMORY_REPORT_MINUTES = 10
TRACE_CHARS = 4000


def escape(text):
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def describe(code):
    if code < 0:
        try:
            return f"killed by signal {-code} ({signal.Signals(-code).name})"
        except ValueError:
            return f"killed by signal {-code}"
    if code == 1:
        return "exit code 1 (xUnit: failed tests or errors, or an exception in the runner)"
    return f"exit code {code}"


def rss_kb(pid):
    """Resident memory in KB of the process and all its descendants, or None (exited, no ps).

    The command is often a wrapper (`dotnet run`, `systemd-run --scope`) whose test host is a child process: sampling only the
    wrapper's own RSS reported 0.17 GB for a test host that was OOM-killed at 35 GB (#1285).
    """
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    children = collections.defaultdict(list)
    rss = {}
    for row in out.splitlines():
        fields = row.split()
        if len(fields) != 3:
            continue
        try:
            child, parent, kb = int(fields[0]), int(fields[1]), int(fields[2])
        except ValueError:
            continue
        rss[child] = kb
        children[parent].append(child)
    if pid not in rss:
        return None
    total, pending, seen = 0, [pid], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        total += rss.get(current, 0)
        pending.extend(children.get(current, ()))
    return total


def swap_used():
    """The system's used swap ("used = 1234.50M" of macOS's vm.swapusage), or None elsewhere: the runners have 7 GB of RAM."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"used = (\S+)", out)
    return match.group(1) if match else None


def gb(kb):
    return "?" if kb is None else f"{kb / 1048576:.2f} GB"


def minute(start):
    seconds = time.monotonic() - start
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def driver_error_kind(line):
    """The part of a driver error line that names its kind: "VK_ERROR_X: message" without numbers and handles."""
    match = re.search(r"VK_ERROR_[A-Z_]+(: [^:(]*)?", line)
    text = match.group(0) if match else line[line.find("[mvk-error]"):]
    return re.sub(r"0x[0-9a-fA-F]+|\d+", "N", text).strip()[:120]


class Trace:
    """The order in which tests and the driver failed, and the process's memory (#580)."""

    def __init__(self):
        self.start = time.monotonic()
        self.failures = []  # [minute, test, first message line]
        self.failure_count = 0
        self.kinds = collections.OrderedDict()  # kind -> [count, minute, lines]
        self.open_context = None  # lines list still collecting the lines after a first driver error
        self.awaiting_message = None  # failure entry waiting for its first message line
        self.peak = None
        self.samples = []  # (minute index, KB)
        self.at_first_failure = None
        self.at_first_driver_error = None
        self.lock = threading.Lock()

    def sample(self, pid, stop_event):
        next_report = 0
        while not stop_event.wait(MEMORY_SAMPLE_SECONDS):
            kb = rss_kb(pid)
            if kb is None:
                continue
            with self.lock:
                self.peak = kb if self.peak is None else max(self.peak, kb)
                elapsed = (time.monotonic() - self.start) / 60
                if elapsed >= next_report:
                    self.samples.append((int(elapsed), kb, swap_used()))
                    next_report = (int(elapsed) // MEMORY_REPORT_MINUTES + 1) * MEMORY_REPORT_MINUTES

    def line(self, line, pid):
        if self.open_context is not None:
            if len(self.open_context) < DRIVER_ERROR_CONTEXT + 1 and not DRIVER_ERROR.search(line) and not FAIL_LINE.match(line):
                self.open_context.append(line.strip())
            else:
                self.open_context = None
        if self.awaiting_message is not None:
            text = line.strip()
            if text:
                self.awaiting_message[2] = text
                self.awaiting_message = None
        fail = FAIL_LINE.match(line)
        if fail:
            self.failure_count += 1
            if self.at_first_failure is None:
                self.at_first_failure = rss_kb(pid)
            if len(self.failures) < FIRST_FAILURES:
                entry = [minute(self.start), fail.group(1), ""]
                self.failures.append(entry)
                self.awaiting_message = entry
            return
        if DRIVER_ERROR.search(line):
            if self.at_first_driver_error is None:
                self.at_first_driver_error = rss_kb(pid)
            kind = driver_error_kind(line)
            if kind in self.kinds:
                self.kinds[kind][0] += 1
            elif len(self.kinds) < DRIVER_ERROR_KINDS:
                lines = [line.strip()]
                last_failed = self.failures[-1][1] if self.failures else "none yet"
                self.kinds[kind] = [1, minute(self.start), lines, self.failure_count, last_failed]
                self.open_context = lines
            else:
                self.kinds.setdefault("(other kinds)", [0, "", [], 0, ""])[0] += 1

    def message(self, name, code):
        with self.lock:
            memory = (f"memory (RSS): peak {gb(self.peak)}, at first failure {gb(self.at_first_failure)}, at first driver error "
                      f"{gb(self.at_first_driver_error)}; by minute: " + ", ".join(f"{m}: {gb(kb)}" + (f" (swap {swap})" if swap else "") for m, kb, swap in self.samples))
        parts = [f"{name}: exit {code}, {minute(self.start)} (m:ss), {self.failure_count} failed tests", memory]
        if self.failures:
            parts.append(f"first {len(self.failures)} failures (m:ss, test, first message line):")
            parts.extend(f"{m} {test} | {text}" for m, test, text in self.failures)
        for kind, (count, first_minute, lines, failures_before, last_failed) in self.kinds.items():
            if kind == "(other kinds)":
                parts.append(f"{count} driver error lines of other kinds")
                continue
            parts.append(f"driver error x{count}, first at {first_minute} after {failures_before} failed tests (last: {last_failed}):")
            parts.extend("  " + line for line in lines)
        text = "\n".join(line[:LINE_CHARS] for line in parts)
        while len(escape(text)) > TRACE_CHARS:
            text = text[:len(text) * 9 // 10]
        return text


def message(name, code, suspicious, tail):
    parts = [f"{name}: {describe(code)}"]
    if suspicious:
        parts.append("suspicious lines:")
        parts.extend(suspicious)
    parts.append(f"last {len(tail)} lines:")
    parts.extend(tail)
    text = "\n".join(line[:LINE_CHARS] for line in parts)
    # Keep the head (exit code, suspicious lines) and the very end (the runner's last words) when it is too long.
    if len(escape(text)) > ANNOTATION_CHARS:
        head, end = text[:ANNOTATION_CHARS // 2 - 100], text[-(ANNOTATION_CHARS // 2 - 100):]
        text = head + "\n...\n" + end
        while len(escape(text)) > ANNOTATION_CHARS:
            text = text[:len(text) * 9 // 10]
    return text


class Cancelled(Exception):
    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


def cancel(signum, frame):
    raise Cancelled(signum)


def signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)
    except (ProcessLookupError, PermissionError):
        # Nobody left (macOS reports EPERM when only zombies are).
        pass


def stop(process, grace=10):
    # The whole process group: a test can run a child test process (Fp8GemmTests.ShortTilesBelowMaxTokensOptIn), which would keep the
    # pipe open past the limit and go on writing to the kernel cache (#572).
    signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    signal_group(process, signal.SIGKILL)


def main(argv):
    minutes = None
    if len(argv) >= 2 and argv[0] == "--timeout":
        minutes, argv = float(argv[1]), argv[2:]
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    name, command = argv[0], argv[1:]
    tail = collections.deque(maxlen=TAIL_LINES)
    suspicious = collections.deque(maxlen=SUSPICIOUS_LINES)
    long_running = collections.OrderedDict()
    teardown = None
    pipelines = None
    fallbacks = []
    fallback_count = 0
    in_failure = False
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    trace = Trace()
    sampling = threading.Event()
    sampler = threading.Thread(target=trace.sample, args=(process.pid, sampling), daemon=True)
    sampler.start()
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    cancelled = None
    expired = threading.Event()
    timer = None
    if minutes is not None:
        def expire():
            expired.set()
            stop(process)
        timer = threading.Timer(minutes * 60, expire)
        timer.daemon = True
        timer.start()
    try:
        for raw in process.stdout:
            sys.stdout.buffer.write(raw)
            sys.stdout.flush()
            # xUnit colours its console output even into a pipe.
            line = ANSI.sub("", raw.decode("utf-8", "replace")).rstrip()
            tail.append(line)
            trace.line(line, process.pid)
            if TEARDOWN.search(line):
                teardown = TEARDOWN.search(line).group(0)
            if PIPELINES.search(line):
                pipelines = line.strip()
            if MTL_FALLBACK.search(line):
                fallback_count += 1
                if len(fallbacks) < MTL_FALLBACK_LINES:
                    fallbacks.append(line.strip()[:LINE_CHARS])
            if LONG_RUNNING.search(line):
                # xUnit repeats the line every -longRunning seconds while the test runs: keep the latest elapsed time per test.
                key = line.split("'")[1] if line.count("'") >= 2 else line
                long_running.pop(key, None)
                long_running[key] = line.strip()
            if "[FAIL]" in line:
                in_failure = True
                continue
            # A failed test's message and stack trace are indented below its [FAIL] line.
            if in_failure and line.startswith("      "):
                continue
            in_failure = False
            if SUSPICIOUS.search(line):
                suspicious.append(line.strip())
        code = process.wait()
    except Cancelled as cancel_signal:
        cancelled = cancel_signal.signum
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stop(process, grace=3)
        process.wait()
        code = -cancelled
    if timer is not None:
        timer.cancel()
    sampling.set()
    timed_out = expired.is_set() and cancelled is None
    if timed_out:
        code = 124
    if teardown is not None:
        print(f"\n::notice title=device-teardown {name}::{escape(name + ': ' + teardown)}", flush=True)
    if pipelines is not None:
        print(f"\n::notice title=vulkan-pipelines {name}::{escape(name + ': ' + pipelines[:LINE_CHARS * 2])}", flush=True)
    if fallback_count:
        text = f"{name}: {fallback_count} segments compiled again on the SIMT kernels after a Metal pipeline failure\n" + "\n".join(fallbacks)
        print(f"\n::warning title=mtl-fallback {name}::{escape(text[:ANNOTATION_CHARS // 2])}", flush=True)
    print(f"\n::notice title=xunit-trace {name}::{escape(trace.message(name, code))}", flush=True)
    if code != 0:
        text = message(name, code, list(suspicious), list(tail))
        if timed_out:
            # A suite that hangs repeats its long-running lines: the tail can miss the tests that ran longest before.
            slow = "".join(line[:LINE_CHARS] + "\n" for line in list(long_running.values())[-5:])
            text = f"{name}: stopped after {minutes:g} minutes (--timeout)\n{slow}" + text
        if cancelled is not None:
            text = f"{name}: cancelled by signal {cancelled} (step timeout or job cancel)\n" + text
        print(f"\n::error title=xunit-exit {name}::{escape(text)}", flush=True)
    elif long_running:
        lines = [f"{name}: {len(long_running)} long-running tests"] + [line[:LINE_CHARS] for line in long_running.values()]
        print(f"\n::notice title=xunit-slow {name}::{escape(chr(10).join(lines)[:ANNOTATION_CHARS // 2])}", flush=True)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
