#!/usr/bin/env python3
"""Nightly failures waiting to be filed as board issues (#1360, docs/nightly-tests.md, CLAUDE.md "Test policy").

The nightly runs (tools/nightly/run.py --upload) put their issue drafts into the artifact store as
nightly/new-failures/<date>-<class>-<host>.json. Machines have no command for creating issues, so agent sessions file them: every
session runs this script at its start. It takes one `mgent artifact ls` when nothing is pending.

  python3 tools/nightly/file-pending.py              # print the pending drafts and claim them for 30 min
  python3 tools/nightly/file-pending.py --mark nightly/new-failures/2026-12-04-cuda-host.json --issues 1401,1402
                                                     # after filing: the .filed marker (issues = the created / existing ones)

For each printed draft: search the board first (list_issues with the printed query); if no open issue covers the test, create_issue
with the draft's title, body, priority, labels and requires as they are. Then --mark the draft file with the issue numbers (new or
already existing). A claim (<name>.claimed) keeps other sessions from filing the same file for 30 minutes; after that an unmarked file
is printed again. --list shows everything without claiming; --json prints machine-readable output. SHARPLIGHT_NIGHTLY_STORE_DIR=<folder>
replaces the store with a local folder (tests).
"""

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store as artifact_store  # noqa: E402

PREFIX = "nightly/new-failures/"
CLAIM_SECONDS = 30 * 60


def pending(store, names, now, tmp, include_claimed=False):
    """[(name, drafts, claim note or None)] of the draft files without a .filed marker (and without a fresh claim)."""
    present = set(names)
    result = []
    for name in sorted(names):
        if not name.endswith(".json") or name + ".filed" in present:
            continue
        claim = None
        if name + ".claimed" in present:
            claim_file = tmp / "claim.json"
            if store.get(name + ".claimed", claim_file):
                try:
                    claim = json.loads(claim_file.read_text())
                except ValueError:
                    claim = None
            if claim and now - claim.get("claimed_at", 0) < CLAIM_SECONDS and not include_claimed:
                continue
        local = tmp / Path(name).name
        if not store.get(name, local):
            print(f"file-pending: could not download {name}", file=sys.stderr)
            continue
        try:
            drafts = json.loads(local.read_text())
        except ValueError:
            print(f"file-pending: {name} is not JSON", file=sys.stderr)
            continue
        result.append((name, drafts, claim))
    return result


def search_query(draft):
    """The list_issues query that finds an issue about the draft's test: Class.Method without the namespace."""
    if draft.get("search"):  # a suite without results (#1380): its own query
        return draft["search"]
    return ".".join(draft.get("test", "").rsplit(".", 2)[-2:]) or draft.get("title", "")


def who():
    return os.environ.get("MGENT_AGENT_ID") or f"{platform.node().split('.')[0]}/{os.getpid()}"


def put_json(store, tmp, name, payload, message):
    path = tmp / "marker.json"
    path.write_text(json.dumps(payload, indent=1))
    return store.put(path, name, message)


def print_text(found):
    total = sum(len(d) for _, d, _ in found)
    print(f"Nightly failures to file: {total} draft(s) in {len(found)} file(s) (tools/nightly/file-pending.py, #1360).")
    print("For each draft: list_issues with the query; if no open issue covers the test, create_issue with the fields as they are.")
    print("Then mark each file filed: python3 tools/nightly/file-pending.py --mark <file> --issues <numbers, new or existing>\n")
    for name, drafts, claim in found:
        print(f"=== {name}" + (f" (claimed by {claim.get('by')})" if claim else ""))
        for index, draft in enumerate(drafts, 1):
            print(f"--- draft {index}/{len(drafts)}: list_issues query: {search_query(draft)!r}")
            print(f"title: {draft.get('title')}")
            print(f"priority: {draft.get('priority', 'high')}")
            print(f"labels: {json.dumps(draft.get('labels', ['nightly']))}")
            print(f"requires: {json.dumps(draft.get('requires', []))}")
            print("body:")
            print(draft.get("body", ""))
            print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mark", metavar="NAME", action="append", help="upload NAME.filed (after filing its drafts)")
    parser.add_argument("--issues", default="", help="with --mark: the issue numbers its drafts went to (comma-separated)")
    parser.add_argument("--note", default="", help="with --mark: a note, e.g. 'duplicate of #1287'")
    parser.add_argument("--list", action="store_true", help="print every unfiled file, claimed or not, and claim nothing")
    parser.add_argument("--no-claim", action="store_true")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)

    store = artifact_store.open_store()
    if not store.available():
        print("file-pending: no artifact store (mgent not found); nothing checked", file=sys.stderr)
        return 0
    with tempfile.TemporaryDirectory(prefix="sl-file-pending-") as folder:
        tmp = Path(folder)
        if options.mark:
            issues = [int(n.strip().lstrip("#")) for n in options.issues.split(",") if n.strip()]
            if not issues and not options.note:
                parser.error("--mark needs --issues (or --note saying why nothing was filed)")
            failed = 0
            for name in options.mark:
                payload = {"filed_at": time.time(), "by": who(), "issues": issues, "note": options.note}
                ok = put_json(store, tmp, name + ".filed", payload,
                              f"nightly drafts filed: {', '.join(f'#{n}' for n in issues) or options.note}")
                print(f"{'marked' if ok else 'FAILED to mark'} {name} filed")
                failed += not ok
            return 1 if failed else 0

        names = store.ls(PREFIX)
        found = pending(store, names, time.time(), tmp, include_claimed=options.list)
        if not options.list and not options.no_claim:
            for name, _, _ in found:
                put_json(store, tmp, name + ".claimed", {"claimed_at": time.time(), "by": who()}, f"nightly drafts being filed by {who()}")
        if options.json:
            print(json.dumps([{"name": n, "claimed": c, "drafts": [{**d, "query": search_query(d)} for d in ds]}
                              for n, ds, c in found], indent=1))
        elif found:
            print_text(found)
        else:
            print("Nightly failures to file: none.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
