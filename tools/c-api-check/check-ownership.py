#!/usr/bin/env python3
"""Checks that sharplight.h states the ownership of every out parameter (#1518).

Every type a function returns through `T **name` (except `char **error`) needs a comment right above its typedef that says who releases
it: `sharplight_free` (one allocation), or the function that releases a handle (`_destroy(` / `_finish(`). Run from the repository root
(tools/c-api-check/run.sh runs it first).
"""
import re
import sys
from pathlib import Path

HEADER = Path(__file__).resolve().parents[2] / "src/Sharplight.Native/include/sharplight.h"


def main() -> int:
    text = HEADER.read_text(encoding="utf-8")
    out_types = set()
    for declaration in re.finditer(r"SHARPLIGHT_API[^;]*?;", text, re.S):
        for type_name, name in re.findall(r"(\w+)\s*\*\*\s*(\w+)", declaration.group(0)):
            if not (type_name == "char" and name == "error"):
                out_types.add(type_name)

    missing = []
    for type_name in sorted(out_types):
        comment = re.search(r"/\*((?:(?!\*/).)*)\*/\s*typedef struct " + re.escape(type_name) + r"\b", text, re.S)
        if comment is None or not re.search(r"sharplight_free|_destroy\(|_finish\(", comment.group(1)):
            missing.append(type_name)

    for type_name in missing:
        print(f"sharplight.h: the comment above `typedef struct {type_name}` does not say who releases it "
              "(sharplight_free() or its _destroy() / _finish() function).", file=sys.stderr)
    if missing:
        return 1
    print(f"check-ownership: {len(out_types)} out-parameter types state their ownership.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
