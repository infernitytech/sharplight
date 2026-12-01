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

--timeout MINUTES stops the test command after that time, prints the ::error (long-running tests and last lines included) and
exits with 124. Set it a few minutes below the step's timeout-minutes: that timeout signals the shell around this script. Two suites
it stopped in macos.yml run 46478640295 left no annotation, and the kernel cache save after one of them failed in tar (#551; a test
process that still wrote to the cache is the likely cause). A SIGINT or SIGTERM that does arrive here stops the command the same way.

usage: xunit-run.py [--timeout MINUTES] NAME COMMAND [ARG ...]
"""

import collections
import re
import signal
import subprocess
import sys
import threading

TAIL_LINES = 25
SUSPICIOUS_LINES = 25
LINE_CHARS = 300
ANNOTATION_CHARS = 4000
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# xUnit's own console lines for failed tests ("[FAIL]" and their stack traces) are in the xunit-failures annotation already.
LONG_RUNNING = re.compile(r"\[Long Running Test\]", re.IGNORECASE)
TEARDOWN = re.compile(r"Device teardown after the last test: [0-9.]+ s")
PIPELINES = re.compile(r"Vulkan pipelines: [1-9][0-9]* created in ")
SUSPICIOUS = re.compile(r"exception|fatal|catastrophic|unhandled|abort|segmentation|crash|long running test|error", re.IGNORECASE)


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


def stop(process, grace=10):
    process.terminate()
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()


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
    in_failure = False
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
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
            if TEARDOWN.search(line):
                teardown = TEARDOWN.search(line).group(0)
            if PIPELINES.search(line):
                pipelines = line.strip()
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
    timed_out = expired.is_set() and cancelled is None
    if timed_out:
        code = 124
    if teardown is not None:
        print(f"\n::notice title=device-teardown {name}::{escape(name + ': ' + teardown)}", flush=True)
    if pipelines is not None:
        print(f"\n::notice title=vulkan-pipelines {name}::{escape(name + ': ' + pipelines[:LINE_CHARS * 2])}", flush=True)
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
