#!/usr/bin/env python3
"""Checks that every listed API break is described for consumers (#658, docs/releasing.md "API compatibility").

`dotnet pack` (SDK package validation, api/ApiCompat.props) fails on a break against the last published version that
api/suppressions/<PackageId>.xml does not list. This script makes sure such a listing is not silent:

- every suppressed type or member must be named in docs/migration.md or a pending docs/migration.d/<issue>.md fragment
  (the member's name, or the type's name for types, constructors, operators and record members);
- every package of the baseline version must still be built from src/ or be named in docs/migration.md (renamed or
  removed packages have no forwarding packages);
- suppression files only exist for packages of the baseline version.

Usage: python3 tools/api-compat/check.py   (from anywhere; exit code 1 lists what is missing)
"""

import importlib.util
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROPS = ROOT / "api" / "ApiCompat.props"
SUPPRESSIONS = ROOT / "api" / "suppressions"
MIGRATION = ROOT / "docs" / "migration.md"
# Breaks of the version in development may still be in per-issue fragments (docs/migration.d/<issue>.md, #1359).
_spec = importlib.util.spec_from_file_location("assemble", ROOT / "tools" / "changelog" / "assemble.py")
assemble = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(assemble)

# Members that stand for their type: constructors, operators and the compiler-generated members of records.
TYPE_MEMBERS = re.compile(r"^(#ctor|#cctor|op_\w+|[<{]Clone[>}]\$|Deconstruct|Equals|GetHashCode|PrintMembers|EqualityContract)$")


def baseline():
    text = PROPS.read_text(encoding="utf-8")
    version = re.search(r"<SharplightApiBaselineVersion>\s*([^<\s]+)\s*</", text).group(1)
    packages = re.search(r"<SharplightApiBaselinePackages>(.*?)</", text, re.S).group(1)
    return version, [p for p in re.sub(r"\s", "", packages).split(";") if p]


def split_doc_id(target):
    """'M:A.B.C.get_X(System.Int32)' -> ('M', ['A', 'B', 'C', 'get_X'])."""
    kind, _, name = target.partition(":")
    name = name.split("(", 1)[0]
    # Generic arity (`1, ``1), a constraint change's parameter and constraint (CP0021: As``1``0:class) and extension block containers
    # (<G>$hash, <M>$hash) are not names a reader knows.
    parts = [re.sub(r"`+\d+.*$", "", p) for p in name.split(".")]
    return kind, parts


def described_name(target):
    """The name docs/migration.md must contain for a suppressed DocId."""
    kind, parts = split_doc_id(target)
    names = [p for p in parts if not p.startswith("<")]
    if kind == "T":
        return names[-1]
    member = re.sub(r"^(get_|set_|add_|remove_)", "", parts[-1])
    if TYPE_MEMBERS.match(member):
        return names[-2]
    return member


def main():
    if not MIGRATION.exists():
        print(f"error: {MIGRATION.relative_to(ROOT)} is missing")
        return 1
    doc = assemble.migration_text()
    version, packages = baseline()
    problems = []

    def named(name):
        return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", doc) is not None

    built = {p.parent.name for p in (ROOT / "src").glob("*/*.csproj")}
    for package in packages:
        if package not in built and not named(package):
            problems.append(f"package {package} ({version}) is no longer built from src/: name it in docs/migration.md")

    count = 0
    for path in sorted(SUPPRESSIONS.glob("*.xml")):
        package = path.stem
        if package not in packages:
            problems.append(f"{path.relative_to(ROOT)}: {package} is not a package of the baseline version {version}")
        for suppression in ET.parse(path).getroot().iter("Suppression"):
            target = suppression.findtext("Target", "").strip()
            diagnostic = suppression.findtext("DiagnosticId", "").strip()
            if not target:
                continue
            count += 1
            name = described_name(target)
            if not named(name):
                problems.append(f"{package}: {diagnostic} {target}: `{name}` is not named in docs/migration.md")

    if problems:
        print(f"API breaks against {version} that docs/migration.md does not describe ({len(problems)}):")
        for p in problems:
            print("  " + p)
        print("Describe them (old -> new) in docs/migration.md; see docs/releasing.md \"API compatibility\".")
        return 1
    print(f"api-compat: {count} listed breaks against {version}, all described in docs/migration.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
