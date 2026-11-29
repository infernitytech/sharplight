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
green steps left nothing readable to say which test). When the step's timeout-minutes cancels it, the runner sends SIGINT or
SIGTERM: the test command is stopped and the ::error is still printed, so a hang shows its long-running tests too.

usage: xunit-run.py NAME COMMAND [ARG ...]
"""

import collections
import re
import signal
import subprocess
import sys

TAIL_LINES = 25
SUSPICIOUS_LINES = 25
LINE_CHARS = 300
ANNOTATION_CHARS = 4000
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# xUnit's own console lines for failed tests ("[FAIL]" and their stack traces) are in the xunit-failures annotation already.
LONG_RUNNING = re.compile(r"\[Long Running Test\]", re.IGNORECASE)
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


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    name, command = argv[0], argv[1:]
    tail = collections.deque(maxlen=TAIL_LINES)
    suspicious = collections.deque(maxlen=SUSPICIOUS_LINES)
    long_running = collections.OrderedDict()
    in_failure = False
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    cancelled = None
    try:
        for raw in process.stdout:
            sys.stdout.buffer.write(raw)
            sys.stdout.flush()
            # xUnit colours its console output even into a pipe.
            line = ANSI.sub("", raw.decode("utf-8", "replace")).rstrip()
            tail.append(line)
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
    except Cancelled as stop:
        cancelled = stop.signum
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        code = -cancelled
    if code != 0:
        text = message(name, code, list(suspicious), list(tail))
        if cancelled is not None:
            text = f"{name}: cancelled by signal {cancelled} (step timeout or job cancel)\n" + text
        print(f"\n::error title=xunit-exit {name}::{escape(text)}", flush=True)
    elif long_running:
        lines = [f"{name}: {len(long_running)} long-running tests"] + [line[:LINE_CHARS] for line in long_running.values()]
        print(f"\n::notice title=xunit-slow {name}::{escape(chr(10).join(lines)[:ANNOTATION_CHARS // 2])}", flush=True)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
