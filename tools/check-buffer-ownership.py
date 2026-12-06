#!/usr/bin/env python3
"""Checks that every public member returning or exposing a buffer has a documented ownership class (#1505, docs/api/buffers.md).

A "buffer" is an array of a numeric element type (`float[]`, `byte[]`, `int[]`, `Half[]`, ... including jagged / nested ones such
as `float[][]` or `IReadOnlyList<float[]>`), `Memory<T>`, `ReadOnlyMemory<T>`, `Span<T>` or `ReadOnlySpan<T>`, anywhere in a public
member's type (return type, property / field type, positional record parameter). Owners (`IMemoryOwner<T>`, `PooledBuffer<T>`) are
not buffers in this sense: their ownership is in their type.

Every such member of `src/` must be listed in the inventory of its area (docs/api/buffers/<area>.md, one file per area so parallel
issues don't touch the same file) with one of the classes `owner` / `caller-buffer` / `borrowed` / `keep` / `input`
(docs/api/buffers.md "Classes"). The inventory is the allow-list: a new public method that returns `float[]` without a row fails CI,
and so does a row whose member no longer exists (converting a method to an owner type removes it from the scan: delete its row).

usage: check-buffer-ownership.py            check (exit code 1 on unlisted or stale members)
       check-buffer-ownership.py --list     print the scanned members (key, file:line, type)
       check-buffer-ownership.py --update   rewrite the inventory tables: keep the class and note of existing rows, add new
                                            members to their area's file as `?` (classify them by hand), drop stale rows
"""
import importlib.util
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INVENTORY = os.path.join(ROOT, "docs", "api", "buffers")
BEGIN = "<!-- inventory:begin -->"
END = "<!-- inventory:end -->"
# The area of a member by its source path (first match); each area has a file docs/api/buffers/<area>.md and a follow-up issue.
AREAS = [
    (r"src/Sharplight\.Core/Tasks/Llm/|src/Sharplight\.Core/Tokenizers/", "llm"),
    (r"src/Sharplight\.Core/Tasks/(Audio|Speech)/|src/Sharplight\.Audio/|src/Sharplight\.Import\.(Kokoro|F5Tts|WhisperCpp|SileroVad|Snac|Xtts|VoxCpm|CosyVoice|Chatterbox|StableAudio|AceStep)/", "speech-audio"),
    (r"src/Sharplight\.Core/(Tasks/(Vision|ImageGeneration|VideoGeneration|VideoEnhancement|ThreeD)|Imaging|Video)/|src/Sharplight\.(ImageCodecs|Video)/"
     r"|src/Sharplight\.Core/Runtime/(ImageDecodeResult|IImageDecoder)", "vision-image"),
    (r"src/Sharplight\.Core/Tasks/(Embeddings|Classification|Scoring|TimeSeries|Bio)/", "embeddings"),
    (r"src/Sharplight\.Distributed/", "distributed"),
    (r"src/Sharplight\.(AspNetCore|Hosting|Extensions\.AI|Hub|ModelFeed|ModelFeed\.Publishing)/", "hosting"),
    (r"src/Sharplight\.Native/", "c-api"),
    (r".", "runtime"),
]
ROW = re.compile(r"^\|\s*`(?P<key>[^`]+)`\s*\|\s*`(?P<type>[^`]*)`\s*\|\s*(?P<cls>[^|]*?)\s*\|\s*(?P<note>.*?)\s*\|\s*$")
CLASSES = {"owner", "caller-buffer", "borrowed", "keep", "input"}
SKIP_DIRS = {"bin", "obj"}

_spec = importlib.util.spec_from_file_location("scopes", os.path.join(ROOT, "tools", "check-single-line-scopes.py"))
_scopes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scopes)
blank_literals = _scopes.blank_literals

NUMERIC = r"(?:byte|sbyte|short|ushort|int|uint|long|ulong|float|double|decimal|Half|BFloat16|nint|nuint|Complex|Vector2|Vector3|Vector4)"
BUFFER_TYPE = re.compile(r"\b" + NUMERIC + r"\??\s*\[[\s,]*\]|\b(?:ReadOnly)?(?:Memory|Span)\s*<")
MODIFIERS = {"public", "private", "protected", "internal", "static", "readonly", "virtual", "override", "abstract", "sealed",
             "new", "async", "extern", "unsafe", "partial", "required", "volatile", "const", "ref", "file", "scoped"}
TYPE_HEADER = re.compile(r"\b(class|struct|interface|record|extension)\b(?:\s+(?:class|struct))?\s*(\w*)")
ATTRIBUTES = re.compile(r"^\s*(?:\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]\s*)+")


def split_top(text, sep=","):
    """Splits on `sep` outside (), <>, [] and {}."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "(<[{":
            depth += 1
        elif c in ")>]}":
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def matching_paren(text, open_index):
    depth = 0
    for i in range(open_index, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def param_type(param):
    """`[In] ref readonly float[] x = null` -> `float[]`."""
    param = ATTRIBUTES.sub("", param)
    param = param.split("=")[0].strip()
    words = param.split()
    while words and words[0] in {"this", "ref", "out", "in", "params", "readonly", "scoped"}:
        words = words[1:]
    return " ".join(words[:-1]) if len(words) > 1 else " ".join(words)


def compact(text):
    return re.sub(r"\s+", " ", text).replace(" ,", ",").replace("< ", "<").replace(" >", ">").strip()


class Frame:
    def __init__(self, kind, name="", public=False, interface=False):
        self.kind = kind          # "type" or "block"
        self.name = name
        self.public = bool(public)
        self.interface = interface


def parse_member(header):
    """Returns (name, type, params or None) of a member declaration header, or None."""
    header = ATTRIBUTES.sub("", header).strip()
    # Cut expression bodies / initializers: `X => ...`, `X = ...` (outside parentheses, not `==`, `<=`, `>=`, `!=`).
    depth = 0
    for i, c in enumerate(header):
        if c in "(<[":
            depth += 1
        elif c in ")>]":
            depth -= 1
        elif c == "=" and depth == 0 and header[i + 1:i + 2] != "=" and header[i - 1:i] not in ("=", "!", "<", ">"):
            header = header[:i].strip()
            break
    if not header or "operator" in header.split() or re.search(r"\b(event|delegate|using|namespace)\b", header):
        return None
    params = None
    paren = header.find("(")
    if paren >= 0:
        close = matching_paren(header, paren)
        if close < 0:
            return None
        params = [param_type(p) for p in split_top(header[paren + 1:close])]
        head = header[:paren].strip()
    else:
        head = header
    head = re.sub(r"<[^<>]*(?:<[^<>]*>[^<>]*)*>\s*$", "", head).strip() if paren >= 0 else head  # generic method parameters
    match = re.search(r"([\w.]+)\s*$", head)
    if not match:
        return None
    name = match.group(1)
    rest = head[:match.start()].strip()
    words = rest.split()
    while words and words[0] in MODIFIERS:
        words = words[1:]
    type_text = " ".join(words)
    if name == "this" and paren < 0:
        index = header.find("[")
        params = [param_type(p) for p in split_top(header[index + 1:header.rfind("]")])] if index >= 0 else []
    return name, compact(type_text), params, rest


def is_public(mods_text, frame):
    mods = set(mods_text.split())
    if "public" in mods:
        return True
    if frame.interface and not ({"private", "protected", "internal"} & mods):
        return True
    return False


def scan_file(path):
    with open(path, encoding="utf-8") as f:
        code = blank_literals(f.read())
    stack = []
    start = 0
    results = []

    def visible_type():
        return bool(stack) and stack[-1].kind == "type" and all(f.public for f in stack if f.kind == "type")

    def type_chain():
        return ".".join(f.name for f in stack if f.kind == "type" and f.name)

    def report(name, type_text, params, line):
        if not BUFFER_TYPE.search(type_text):
            return
        signature = f"({', '.join(compact(p) for p in params)})" if params is not None else ""
        results.append((f"{type_chain()}.{name}{signature}", type_text, os.path.relpath(path, ROOT), line))

    def record_parameters(stripped, type_match, line):
        paren = stripped.find("(", type_match.end())
        if paren < 0:
            return
        close = matching_paren(stripped, paren)
        for param in split_top(stripped[paren + 1:close]):
            param = ATTRIBUTES.sub("", param).split("=")[0].strip()
            words = param.split()
            if len(words) >= 2:
                report(words[-1], compact(" ".join(words[:-1])), None, line)

    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        if c in "{;}" or (c == "=" and code[i + 1:i + 2] == ">" and stack and stack[-1].kind == "type"):
            header = code[start:i]
            line = code.count("\n", 0, start + len(header) - len(header.lstrip())) + 1
            stripped = ATTRIBUTES.sub("", header).strip()
            if c == "{":
                type_match = TYPE_HEADER.search(stripped)
                parent_public = not stack or all(f.public for f in stack if f.kind == "type")
                if type_match and (not stack or stack[-1].kind == "type") and "(" not in stripped[:type_match.start()] \
                        and "=" not in stripped[:type_match.start()]:
                    kind, name = type_match.group(1), type_match.group(2)
                    mods = stripped[:type_match.start()].split()
                    if kind == "extension":
                        public = parent_public
                    else:
                        public = parent_public and ("public" in mods or (bool(stack) and stack[-1].interface
                                                                               and not {"private", "internal"} & set(mods)))
                    frame = Frame("type", name if kind != "extension" else "", public, kind == "interface")
                    stack.append(frame)
                    if kind == "record" and public:
                        record_parameters(stripped, type_match, line)
                else:
                    if visible_type():
                        member = parse_member(stripped)
                        if member and is_public(member[3], stack[-1]):
                            report(member[0], member[1], member[2], line)
                    stack.append(Frame("block"))
                start = i + 1
            elif c == "}":
                if stack:
                    stack.pop()
                start = i + 1
            elif c == ";":
                if visible_type():
                    type_match = TYPE_HEADER.search(stripped)
                    if type_match and type_match.group(1) == "record" and "(" in stripped:
                        if all(f.public for f in stack if f.kind == "type") and re.search(r"\bpublic\b", stripped[:type_match.start()]):
                            stack.append(Frame("type", type_match.group(2), True))
                            record_parameters(stripped, type_match, line)
                            stack.pop()
                    else:
                        member = parse_member(stripped)
                        if member and is_public(member[3], stack[-1]):
                            report(member[0], member[1], member[2], line)
                elif not stack or stack[-1].kind == "block" and not any(f.kind == "type" for f in stack):
                    # Top-level positional record without a body: `public sealed record Foo(float[] X);`
                    type_match = TYPE_HEADER.search(stripped)
                    if type_match and type_match.group(1) == "record" and "public" in stripped[:type_match.start()].split():
                        stack.append(Frame("type", type_match.group(2), True))
                        record_parameters(stripped, type_match, line)
                        stack.pop()
                start = i + 1
            else:  # expression-bodied member `=>`: report at the arrow, then skip to the terminating ';' at this depth
                if visible_type():
                    member = parse_member(stripped + " => x")
                    if member and is_public(member[3], stack[-1]):
                        report(member[0], member[1], member[2], line)
                depth = 0
                j = i + 2
                while j < n:
                    if code[j] in "({[":
                        depth += 1
                    elif code[j] in ")}]":
                        depth -= 1
                    elif code[j] == ";" and depth == 0:
                        break
                    j += 1
                i = j
                start = j + 1
        i += 1
    return results



def scan():
    members = []
    for directory, dirs, files in os.walk(os.path.join(ROOT, "src")):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            if name.endswith(".cs"):
                members.extend(scan_file(os.path.join(directory, name)))
    return members


def area_of(path):
    for pattern, area in AREAS:
        if re.match(pattern, path):
            return area
    return "runtime"


def read_inventory():
    """{area: (text before the table, rows {key: (type, cls, note)}, text after the table)}"""
    areas = {}
    if not os.path.isdir(INVENTORY):
        return areas
    for name in sorted(os.listdir(INVENTORY)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(INVENTORY, name), encoding="utf-8") as f:
            text = f.read()
        if BEGIN not in text or END not in text:
            raise SystemExit(f"docs/api/buffers/{name}: no {BEGIN} ... {END} table")
        head, rest = text.split(BEGIN, 1)
        table, tail = rest.split(END, 1)
        rows = {}
        for line in table.splitlines():
            match = ROW.match(line)
            if match:
                rows[match.group("key")] = (match.group("type"), match.group("cls"), match.group("note"))
        areas[name[:-3]] = (head, rows, tail)
    return areas


def escape(text):
    return text.replace("|", "\\|")


def write_inventory(areas):
    os.makedirs(INVENTORY, exist_ok=True)
    for area, (head, rows, tail) in sorted(areas.items()):
        lines = ["", "| Member | Type | Class | Note |", "| --- | --- | --- | --- |"]
        for key in sorted(rows):
            type_text, cls, note = rows[key]
            lines.append(f"| `{key}` | `{type_text}` | {cls} | {note} |")
        with open(os.path.join(INVENTORY, area + ".md"), "w", encoding="utf-8") as f:
            f.write(head + BEGIN + "\n".join(lines) + "\n" + END + tail)


def main(argv):
    members = scan()
    if "--list" in argv:
        for key, type_text, path, line in members:
            print(f"{key}\t{path}:{line}\t{type_text}")
        print(f"{len(members)} member(s)", file=sys.stderr)
        return 0

    areas = read_inventory()
    listed = {}
    for area, (_, rows, _) in areas.items():
        for key, row in rows.items():
            listed.setdefault(key, (area, row))
    scanned = {}
    for key, type_text, path, line in members:
        scanned.setdefault(key, (type_text, path, line))

    if "--update" in argv:
        for area, (head, rows, tail) in areas.items():
            for key in [k for k in rows if k not in scanned]:
                del rows[key]
        for key, (type_text, path, line) in scanned.items():
            if key in listed:
                area, (_, cls, note) = listed[key]
                areas[area][1][key] = (escape(type_text), cls, note)
                continue
            area = area_of(path)
            if area not in areas:
                areas[area] = (f"# Buffer inventory: {area}\n\nSee [../buffers.md](../buffers.md).\n\n", {}, "\n")
            areas[area][1][key] = (escape(type_text), "?", "")
        write_inventory(areas)
        print(f"Updated docs/api/buffers/: {len(scanned)} member(s).")
        return 0

    problems = []
    for key, (type_text, path, line) in sorted(scanned.items()):
        if key not in listed:
            problems.append(f"{path}:{line}: public member `{key}` returns or exposes `{type_text}` without an ownership class in "
                            f"docs/api/buffers/{area_of(path)}.md (docs/api/buffers.md; `--update` adds the row)")
        elif listed[key][1][1] not in CLASSES:
            problems.append(f"docs/api/buffers/{listed[key][0]}.md: `{key}` has class '{listed[key][1][1]}' (one of {', '.join(sorted(CLASSES))})")
    for key, (area, _) in sorted(listed.items()):
        if key not in scanned:
            problems.append(f"docs/api/buffers/{area}.md: `{key}` is no public buffer member any more; delete the row (`--update`)")
    for problem in problems:
        print(problem)
    print(f"{len(problems)} buffer ownership problem(s)." if problems else f"OK: {len(scanned)} public buffer members, each classified.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
