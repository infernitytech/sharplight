#!/usr/bin/env python3
"""Prints the counts and failed tests of xUnit result files and repeats them as GitHub annotations (#261).

Check-run annotations of the public mirror are readable without a GitHub token (job logs, step summaries and artifacts are not),
so the swarm reads CI test results through them: bench/arm64/read_ci_results.py --tests. One ::notice (title "xunit-counts")
holds the counts of every file, one ::error per file with failures (title "xunit-failures <file>") lists its failed tests; a
missing file (the test process crashed before writing it) is an error too. GitHub keeps at most 10 errors and 10 notices per
step, hence one annotation per file rather than per test.

usage: xunit-annotations.py RESULT.xml [RESULT.xml ...]
"""

import os
import sys
import xml.etree.ElementTree as ElementTree

MAX_FAILURES = 40
MESSAGE_CHARS = 300


def escape(text):
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def one_line(text):
    return " ".join(text.split())


def main(paths):
    counts = []
    errors = []
    for path in paths:
        name = os.path.basename(path).removesuffix(".xml")
        if not os.path.isfile(path):
            counts.append(f"{name}: no result file")
            errors.append((name, "no result file (step skipped, or the test process did not finish)"))
            print(f"=== {name}: no result file")
            continue
        root = ElementTree.parse(path).getroot()
        totals = {key: 0 for key in ("total", "passed", "failed", "skipped")}
        for assembly in root.iter("assembly"):
            for key in totals:
                totals[key] += int(assembly.get(key) or 0)
        line = f"{name}: total {totals['total']}, passed {totals['passed']}, failed {totals['failed']}, skipped {totals['skipped']}"
        counts.append(line)
        print(f"=== {line}")
        failed = [test for test in root.iter("test") if test.get("result") == "Fail"]
        lines = []
        for test in failed:
            message = one_line(test.findtext("failure/message") or "")[:MESSAGE_CHARS]
            print(f"FAIL {test.get('name')} | {message}")
            lines.append(f"{test.get('name')} | {message}")
        # Errors outside of tests (assembly or collection failures) leave no failed test behind.
        for error in root.iter("error"):
            message = one_line(error.findtext("failure/message") or "")[:MESSAGE_CHARS]
            print(f"ERROR {error.get('type')} {error.get('name') or ''} | {message}")
            lines.append(f"[{error.get('type')}] {error.get('name') or ''} | {message}")
        if lines:
            if len(lines) > MAX_FAILURES:
                lines = lines[:MAX_FAILURES] + [f"... and {len(lines) - MAX_FAILURES} more"]
            errors.append((name, "\n".join(lines)))

    print(f"::notice title=xunit-counts::{escape(chr(10).join(counts))}", flush=True)
    for name, text in errors:
        print(f"::error title=xunit-failures {name}::{escape(text)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
