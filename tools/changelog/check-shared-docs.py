#!/usr/bin/env python3
"""Fails when a change appends to the shared docs instead of writing a per-issue fragment (#1359).

Parallel branches that append to the same file conflict in the mgent server's merge (`git merge-tree`, no merge drivers), so
entries go into files of their own (tools/changelog/assemble.py). This check compares HEAD with its base and flags:

- CHANGELOG.md: added lines in the "(in development)" section -> changelog.d/<issue>.md
- docs/migration.md: added lines in the newest "X.Y → X.Z" section -> docs/migration.d/<issue>.md
- docs/benchmarks.md, docs/model-support.md: a new heading or anchor (a new section), lines appended at the end, or an edited
  generated index -> docs/benchmarks/<issue>.md, docs/model-support/<issue>.md

Editing existing text in place (a hunk that adds no more lines than it removes) is allowed. A change that deletes changelog.d /
migration.d fragments (the release procedure's assembly) may add to CHANGELOG.md / migration.md; a change of tools/changelog/
itself is not checked; an index edit that matches the generated index while adding no section file is a refresh.

Base: --base REV, else the merge base with origin/$GITHUB_BASE_REF (pull requests) or origin/main, else HEAD^1 (a push to main:
the merge commit's first parent).

Usage: python3 tools/changelog/check-shared-docs.py [--base REV]
"""

import argparse
import importlib.util
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("assemble", pathlib.Path(__file__).with_name("assemble.py"))
assemble = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assemble)

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
NEW_SECTION = re.compile(r"^(#{1,3} |<a id=)")


def git(*args, check=True):
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result


def rev(name):
    r = git("rev-parse", "--verify", "--quiet", name, check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def find_base(explicit):
    if explicit:
        return explicit
    head = rev("HEAD")
    for ref in (f"origin/{os.environ['GITHUB_BASE_REF']}" if os.environ.get("GITHUB_BASE_REF") else None, "origin/main"):
        if ref and rev(ref):
            base = git("merge-base", "HEAD", ref, check=False).stdout.strip()
            if base and base != head:
                return base
    return rev("HEAD^1")


def hunks(base, path):
    """(old_start, old_count, new_start, new_count, added lines) of `git diff -U0 base HEAD -- path`."""
    out, current = [], None
    for line in git("diff", "-U0", "--no-color", base, "HEAD", "--", path).stdout.splitlines():
        m = HUNK.match(line)
        if m:
            current = [int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1), []]
            out.append(current)
        elif current is not None and line.startswith("+") and not line.startswith("+++"):
            current[4].append(line[1:])
    return out


def head_lines(path):
    r = git("show", f"HEAD:{path}", check=False)
    return r.stdout.splitlines() if r.returncode == 0 else []


def section_range(lines, heading):
    """1-based [first, last] lines of the first `## ` section whose heading matches, or None."""
    start = next((i for i, l in enumerate(lines) if heading.match(l)), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return start + 1, end


def grows_inside(hunk, span):
    old_start, old_count, new_start, new_count, _ = hunk
    if span is None or new_count <= old_count:
        return False
    return new_start <= span[1] and new_start + max(new_count, 1) - 1 >= span[0]


def changed(base, prefix, status):
    out = git("diff", "--name-status", "--no-renames", base, "HEAD", "--", prefix).stdout.splitlines()
    return [l.split("\t", 1)[1] for l in out if l.startswith(status)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base")
    args = parser.parse_args()
    base = find_base(args.base)
    if not base:
        print("check-shared-docs: no base commit, nothing to compare")
        return 0
    if changed(base, "tools/changelog/", ""):
        print("check-shared-docs: tools/changelog/ changed in this range, not checked")
        return 0

    problems = []

    def flag_section(path, heading, fragment_dir, what):
        if changed(base, fragment_dir + "/", "D"):
            return  # the release procedure assembled the fragments into the document
        span = section_range(head_lines(path), heading)
        for hunk in hunks(base, path):
            if grows_inside(hunk, span):
                problems.append(f"{path}:{hunk[2]}: {len(hunk[4])} lines added to {what}; write {fragment_dir}/<issue>.md instead")

    flag_section("CHANGELOG.md", assemble.DEV_HEADING, "changelog.d", "the development section")
    flag_section("docs/migration.md", assemble.MIGRATION_HEADING, "docs/migration.d", "the newest migration section")

    for index in assemble.INDEXES.values():
        path = assemble.rel(index.doc)
        folder = assemble.rel(index.folder)
        lines = head_lines(path)
        if not lines:
            continue
        try:
            block = (lines.index(index.begin) + 1, lines.index(index.end) + 1)
        except ValueError:
            problems.append(f"{path}: the generated index block ({index.begin}) is missing")
            continue
        refresh = not changed(base, folder + "/", "A") and lines[block[0]:block[1] - 1] == assemble.index_lines(index)
        for hunk in hunks(base, path):
            old_start, old_count, new_start, new_count, added = hunk
            last = new_start + max(new_count, 1) - 1
            if new_start <= block[1] and last >= block[0]:
                if not refresh:
                    problems.append(f"{path}:{new_start}: the index is generated; leave it to "
                                    f"`tools/changelog/assemble.py {index.key} --write` at release")
            elif new_count > old_count and (any(NEW_SECTION.match(l) for l in added) or last >= len(lines)):
                problems.append(f"{path}:{new_start}: new section in the shared file; write {folder}/<issue>.md instead")

    if problems:
        print(f"Shared docs appended to directly ({len(problems)}), base {base[:10]}; one file per issue instead (CLAUDE.md, "
              "\"Board and branches\"):")
        for p in problems:
            print("  " + p)
        return 1
    print(f"check-shared-docs: no appends to the shared docs since {base[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
