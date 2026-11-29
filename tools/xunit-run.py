#!/usr/bin/env python3
"""Runs a test command and repeats why it failed as a GitHub annotation when it exits non-zero (#392).

tools/xunit-annotations.py reports failed tests from the result XML, but an xUnit v3 process can exit 1 with every test passed:
the runner returns 1 when it caught an exception of its own (it prints "ExceptionType: message" to the console only), and a
process killed by a signal or a crashed runtime leaves no failed test behind either (macos.yml run 46283596035: "Vulkan suite,
core" exited 1 with "total 814, passed 813, failed 0, skipped 1"). Job logs need a token, check-run annotations do not, so on a
non-zero exit this prints one ::error (title "xunit-exit NAME") with the exit code, the console's suspicious lines (exceptions,
fatal errors, crashes, long-running tests) and its last lines; bench/arm64/read_ci_results.py --tests reads it. The console
output is passed through unchanged and the command's exit code is returned (128 + N for signal N, like a shell).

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


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    name, command = argv[0], argv[1:]
    tail = collections.deque(maxlen=TAIL_LINES)
    suspicious = collections.deque(maxlen=SUSPICIOUS_LINES)
    in_failure = False
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for raw in process.stdout:
        sys.stdout.buffer.write(raw)
        sys.stdout.flush()
        # xUnit colours its console output even into a pipe.
        line = ANSI.sub("", raw.decode("utf-8", "replace")).rstrip()
        tail.append(line)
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
    if code != 0:
        print(f"\n::error title=xunit-exit {name}::{escape(message(name, code, list(suspicious), list(tail)))}", flush=True)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
