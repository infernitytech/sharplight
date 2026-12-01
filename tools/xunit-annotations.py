#!/usr/bin/env python3
"""Prints the counts and failed tests of xUnit result files and repeats them as GitHub annotations (#261).

Check-run annotations of the public mirror are readable without a GitHub token (job logs, step summaries and artifacts are not),
so the swarm reads CI test results through them: bench/arm64/read_ci_results.py --tests. One ::notice (title "xunit-counts")
holds the counts of every file, one ::error per file with failures (title "xunit-failures <file>") lists its failed tests; a
missing file (the test process crashed before writing it) is an error too. GitHub keeps at most 10 errors and 10 notices per
step and cuts each message at 4096 characters (#294: run 46220253738 showed 21 of 43 failures), hence one annotation per file
rather than per test, continued in "xunit-failures <file> (2)", ... while the step's 10 errors last: every file with failures
gets one, the rest go to the longest lists in order. Test names drop the common "Sharplight." namespace prefix.

usage: xunit-annotations.py RESULT.xml [RESULT.xml ...]
"""

import os
import sys
import xml.etree.ElementTree as ElementTree

MAX_FAILURES = 80
MESSAGE_CHARS = 200
# Diff.Check's int32 mismatches append " | rows: ..." (the failing row on both devices, the other int32 outputs' row, #591): kept longer.
ROWS_MESSAGE_CHARS = 900
ANNOTATION_CHARS = 4000
MAX_ERRORS = 10


def escape(text):
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def one_line(text):
    return " ".join(text.split())


def message_of(node):
    text = one_line(node.findtext("failure/message") or "")
    return text[:ROWS_MESSAGE_CHARS if " | rows: " in text else MESSAGE_CHARS]


def short_name(name):
    # "Sharplight.Vulkan.Tests.F16RangeTests.X(...)" -> "Vulkan.Tests.F16RangeTests.X(...)"
    return name.removeprefix("Sharplight.")


def chunks(lines):
    """Lines joined into messages of at most ANNOTATION_CHARS characters (after escaping a line break is 3 characters)."""
    out, current, size = [], [], 0
    for line in lines:
        line = line[:ANNOTATION_CHARS - 10]
        cost = len(escape(line)) + 3
        if current and size + cost > ANNOTATION_CHARS:
            out.append(current)
            current, size = [], 0
        current.append(line)
        size += cost
    if current:
        out.append(current)
    return out


def annotations(errors):
    """(title, text) pairs: one per file first, continuations while MAX_ERRORS lasts; a cut-off list says how many lines it lost."""
    parts = [(name, chunks(lines)) for name, lines in errors]
    budget = {name: 1 for name, _ in parts}
    spare = MAX_ERRORS - len(parts)
    while spare > 0:
        open_parts = [(len(c) - budget[name], name) for name, c in parts if len(c) > budget[name]]
        if not open_parts:
            break
        budget[max(open_parts)[1]] += 1
        spare -= 1
    out = []
    for name, c in parts[:MAX_ERRORS]:
        kept = c[:budget[name]]
        lost = sum(len(x) for x in c[budget[name]:])
        for i, lines in enumerate(kept):
            text = "\n".join(lines)
            if lost and i == len(kept) - 1:
                text = text[:ANNOTATION_CHARS - 40] + f"\n... and {lost} more"
            out.append((f"xunit-failures {name}" + (f" ({i + 1})" if i > 0 else ""), text))
    return out


def main(paths):
    counts = []
    errors = []
    for path in paths:
        name = os.path.basename(path).removesuffix(".xml")
        if not os.path.isfile(path):
            counts.append(f"{name}: no result file")
            errors.append((name, ["no result file (step skipped, or the test process did not finish)"]))
            print(f"=== {name}: no result file")
            continue
        root = ElementTree.parse(path).getroot()
        totals = {key: 0 for key in ("total", "passed", "failed", "skipped", "not-run", "errors")}
        for assembly in root.iter("assembly"):
            for key in totals:
                totals[key] += int(assembly.get(key) or 0)
        line = f"{name}: total {totals['total']}, passed {totals['passed']}, failed {totals['failed']}, skipped {totals['skipped']}"
        if totals["not-run"]:
            line += f", not run {totals['not-run']}"
        if totals["errors"]:
            line += f", errors {totals['errors']}"
        counts.append(line)
        print(f"=== {line}")
        failed = [test for test in root.iter("test") if test.get("result") == "Fail"]
        lines = []
        for test in failed:
            message = message_of(test)
            print(f"FAIL {test.get('name')} | {message}")
            lines.append(f"{short_name(test.get('name') or '')} | {message}")
        # Errors outside of tests (assembly or collection failures) leave no failed test behind.
        for error in root.iter("error"):
            message = message_of(error)
            print(f"ERROR {error.get('type')} {error.get('name') or ''} | {message}")
            lines.append(f"[{error.get('type')}] {error.get('name') or ''} | {message}")
        if lines:
            if len(lines) > MAX_FAILURES:
                lines = lines[:MAX_FAILURES] + [f"... and {len(lines) - MAX_FAILURES} more"]
            errors.append((name, lines))

    print(f"::notice title=xunit-counts::{escape(chr(10).join(counts))}", flush=True)
    for title, text in annotations(errors):
        print(f"::error title={title}::{escape(text)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
