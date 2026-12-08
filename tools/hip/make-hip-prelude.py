#!/usr/bin/env python3
"""Regenerates src/Sharplight.Hip/Prelude/hip_prelude.h, the CUDA prelude the HIP provider puts in place of Slang's (#2065).

Slang emits CUDA C++ for the CUDA provider with its own prelude (vector types and operators, wave intrinsics, textures, surfaces,
atomics, OptiX) in front of every kernel. Most of it is plain C++ that hiprtc compiles; the rest is PTX inline assembly or CUDA-only
types. This tool takes Slang's prelude from one dumped kernel, puts hip_compat.h in front of it, compiles it with hiprtc and removes
the top-level declarations hiprtc rejects (keeping the preprocessor conditionals around them) until it compiles, then appends
hip_epilogue.h (HIP forms of what was removed and the kernels use). Run it after a Slang upgrade changes the prelude:

  SHARPLIGHT_CUDA_DUMP_SOURCE=$SHARPLIGHT_SCRATCH/cudadump <any CUDA compile, e.g. Cuda.Tests ProfileDeviceCompilesEveryKernelOfAWorkload>
  python3 tools/hip/make-hip-prelude.py --source $SHARPLIGHT_SCRATCH/cudadump/elementwise_main_*.cu --hiprtc-dir <dir with libhiprtc.so.7>

It also writes hip_prelude.index (#2078): the top-level declarations of Slang's part with the names each defines and refers to, from
which HipPrelude gives every kernel only the declarations it reaches (most kernels need ~20 % of the 8,700 lines; hiprtc spent ~0.13 s
per kernel parsing the whole prelude). `--index-only` rewrites just the index from the checked-in hip_prelude.h (after editing the
analysis here).

Without ROCm installed, the pip packages of AMD's ROCm SDK carry hiprtc (no GPU needed):
  uv venv rocm && . rocm/bin/activate && uv pip install --index-url https://repo.amd.com/rocm/whl/gfx110X-all/ "rocm[devel]"
  (hiprtc then is in rocm/lib/python3.*/site-packages/_rocm_sdk_core/lib).
"""
import argparse
import ctypes
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRELUDE_DIR = os.path.join(ROOT, "src", "Sharplight.Hip", "Prelude")

# Must match HiprtcTranslator: the headers the prelude includes and the options it compiles with.
HEADERS = {
    "cuda_fp16.h": "// hiprtc has the half types built in\n",
    "cuda_bf16.h": "// hiprtc has the bfloat16 types built in\n",
    "cuda_fp8.h": "// hiprtc has the 8-bit float types built in\n",
    "optix.h": "// no OptiX on HIP\n",
    "cstdint": "// hip_compat.h defines the fixed-width integer types\n",
    "stdio.h": "// no stdio in device code\n",
}
OPTIONS = ["-O3", "-std=c++17", "-w", "-DSLANG_CUDA_ENABLE_HALF", "-DSLANG_CUDA_ENABLE_BF16", "-DSLANG_CUDA_ENABLE_FP8"]
COND = re.compile(r"^\s*#\s*(if|ifdef|ifndef|else|elif|endif)\b")
IDENT = re.compile(r"[A-Za-z_]\w*")
SLANG_START = "#ifndef SLANG_CUDA_PRELUDE_H"
EPILOGUE_START = "// ---- Sharplight HIP epilogue"


def load_hiprtc(directory):
    names = ["libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"] if os.name != "nt" else ["hiprtc0700.dll", "hiprtc0605.dll"]
    for name in names:
        path = os.path.join(directory, name) if directory else name
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    sys.exit(f"hiprtc not found in {directory or 'the library path'}")


def compile_source(rtc, source, arch):
    prog = ctypes.c_void_p()
    names = (ctypes.c_char_p * len(HEADERS))(*[k.encode() for k in HEADERS])
    texts = (ctypes.c_char_p * len(HEADERS))(*[v.encode() for v in HEADERS.values()])
    if rtc.hiprtcCreateProgram(ctypes.byref(prog), source.encode(), b"prelude.cu", len(HEADERS), texts, names) != 0:
        sys.exit("hiprtcCreateProgram failed")
    opts = ["-ferror-limit=0", f"--offload-arch={arch}", *OPTIONS]
    result = rtc.hiprtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts]))
    size = ctypes.c_size_t()
    rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value + 1)
    rtc.hiprtcGetProgramLog(prog, log)
    rtc.hiprtcDestroyProgram(ctypes.byref(prog))
    return result, log.value.decode(errors="replace")


def extract_prelude(source):
    start = source.index("#ifndef SLANG_CUDA_PRELUDE_H")
    end = source.index("\n#line", start)
    return source[start:source.rindex("#endif", start, end) + len("#endif")]


def top_level_units(lines):
    """Groups line indices into top-level declarations: preprocessor lines (with continuations) or brace-balanced code up to ; or }."""
    units, current, depth, continued = [], [], 0, False
    for i, line in enumerate(lines):
        current.append(i)
        stripped = line.strip()
        if continued or stripped.startswith("#"):
            continued = line.rstrip().endswith("\\")
            if not continued and depth == 0:
                units.append(current)
                current = []
            continue
        code = re.sub(r'"([^"\\]|\\.)*"', '""', re.sub(r"//.*", "", line))
        depth += code.count("{") - code.count("}")
        if depth == 0 and (stripped.endswith("}") or stripped.endswith(";") or stripped == ""):
            units.append(current)
            current = []
    if current:
        units.append(current)
    return units


# ---- The declaration index (#2078) ----
# Per top-level declaration of Slang's part: the names it defines (keys) and the names it refers to (refs). HipPrelude keeps a
# declaration when the kernel (or the epilogue, or another kept declaration) names one of its keys; operator overloads have no
# name, so they are kept when every prelude name among their refs is kept (an operator over a type the kernel never sees goes).
# Preprocessor conditionals, other directives and declarations without a recognizable name are always kept. A kernel that does not
# compile with its selection is compiled again with the whole prelude (HiprtcTranslator), so a miss costs time, not correctness.

def strip_code(code):
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return re.sub(r'"([^"\\]|\\.)*"', '""', code)


def skip_template(code):
    code = code.lstrip()
    while code.startswith("template") and "<" in code:
        depth = 0
        for j in range(code.index("<"), len(code)):
            if code[j] == "<":
                depth += 1
            elif code[j] == ">":
                depth -= 1
                if depth == 0:
                    break
        code = code[j + 1:].lstrip()
    return code


def key_of(code):
    """The name one declaration defines, "operator" for an operator overload, None when it has no recognizable one."""
    c = skip_template(code)
    if not c:
        return None
    for pattern in (r"namespace\s+(\w+)", r"(?:struct|class|union|enum(?:\s+class)?)\s+(?:__align__\s*\(\s*\d+\s*\)\s*)?(\w+)", r"using\s+(\w+)\s*="):
        m = re.match(pattern, c)
        if m:
            return m.group(1)
    if c.startswith("typedef"):
        ids = IDENT.findall(c.split(";")[0])
        return ids[-1] if ids else None
    head = c.split("{")[0]
    m = re.search(r"(\w+)\s*(?:<[^()]*>)?\s*::\s*(?:~?\w+|operator\b)", head.split("(")[0])
    if m:
        return m.group(1)  # a member defined outside its class belongs to the class
    if re.search(r"\boperator\b", head):
        return "operator"
    m = re.search(r"(\w+)\s*(?:<[^()]*>)?\s*\(", head)
    if m:
        return None if m.group(1) in ("__align__", "__launch_bounds__", "alignas", "__attribute__", "__declspec") else m.group(1)
    m = re.search(r"(\w+)\s*(?:\[[^\]]*\])?\s*(?:=|;)", head)
    return m.group(1) if m else None


def expand(code, macros):
    """The text of the function-like macro invocations in code, with arguments substituted and ## pasted (int##4 -> int4)."""
    out = []
    for m in re.finditer(r"(\w+)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)", code):
        if m.group(1) not in macros:
            continue
        params, body = macros[m.group(1)]
        args = dict(zip(params, (a.strip() for a in re.split(r",(?![^()]*\))", m.group(2)))))
        out.append(re.sub(r"\s*##\s*", "", re.sub(r"\w+", lambda t: args.get(t.group(0), t.group(0)), body)))
    return "\n".join(out)


def analyze(lines):
    """(units, [(keys, refs)]) of the declarations in lines; keys None = always kept."""
    units = top_level_units(lines)
    texts = [strip_code("\n".join(lines[i] for i in u)).strip() for u in units]
    macros = {}
    for t in texts:
        m = re.match(r"#\s*define\s+(\w+)\s*\(([^)]*)\)", t)
        if m:
            macros[m.group(1)] = ([a.strip() for a in m.group(2).split(",")], t[m.end():].replace("\\\n", "\n"))
    info = []
    for t in texts:
        if not t:
            info.append((None, set()))
        elif t.startswith("#"):
            m = re.match(r"#\s*define\s+(\w+)", t)
            info.append(({m.group(1)}, set(IDENT.findall(t[m.end():]))) if m else (None, set()))
        else:
            key, refs = key_of(t), set(IDENT.findall(t))
            keys = {key} if key else None
            if key in macros:  # a macro invocation defines what its expansion defines (SLANG_MAKE_VECTOR(int): make_int2 ... make_int4)
                expansion = expand(t, macros)
                refs |= set(IDENT.findall(expansion))
                for _ in range(8):  # invocations of other macros in the expansion (GET_VECTOR_TYPE_IMPL_N -> GET_VECTOR_TYPE_IMPL)
                    if key_of(expansion) not in macros:
                        break
                    expansion = expand(expansion, macros)
                    refs |= set(IDENT.findall(expansion))
                lines_of = expansion.split("\n")
                keys = {key_of("\n".join(lines_of[i] for i in u)) for u in top_level_units(lines_of)} - {None} or keys
            info.append((keys, refs))
    return units, info


def write_index(prelude_path):
    lines = open(prelude_path).read().split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith(SLANG_START))
    end = next(i for i, l in enumerate(lines) if l.startswith(EPILOGUE_START))
    units, info = analyze(lines[start:end])
    names = {k for keys, _ in info if keys for k in keys} - {"operator"}
    epilogue_refs = set(IDENT.findall(strip_code("\n".join(lines[end:])))) & names

    def field(values):
        return ",".join(sorted(values)) or "-"

    out = ["# Generated by tools/hip/make-hip-prelude.py (do not edit): the top-level declarations of Slang's part of hip_prelude.h.",
           "# roots <names the epilogue uses>; then per declaration: <first line (0-based)> <line count> <keys | * = always kept>",
           "# <operator conditions: - = not an operator, * = an operator without conditions> <refs>",
           "roots " + field(epilogue_refs)]
    for u, (keys, refs) in zip(units, info):
        refs = (refs & names) - (keys or set())
        if keys is None:
            out.append(f"{start + u[0]} {len(u)} * - {field(refs)}")
            continue
        operator = "operator" in keys
        conditions = field(refs) if operator else "-"
        out.append(f"{start + u[0]} {len(u)} {field(keys - {'operator'})} {'*' if operator and conditions == '-' else conditions} {field(refs)}")
    path = os.path.splitext(prelude_path)[0] + ".index"
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print(f"{path}: {len(units)} declarations")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", help="a kernel dumped with SHARPLIGHT_CUDA_DUMP_SOURCE (glob allowed)")
    parser.add_argument("--index-only", action="store_true", help="only rewrite hip_prelude.index from the existing hip_prelude.h")
    parser.add_argument("--hiprtc-dir", default=os.environ.get("SHARPLIGHT_HIP_RUNTIME_DIR", ""))
    parser.add_argument("--arch", default="gfx1100")
    args = parser.parse_args()
    if args.index_only:
        write_index(os.path.join(PRELUDE_DIR, "hip_prelude.h"))
        return
    if not args.source:
        parser.error("--source is required")
    source_path = sorted(glob.glob(args.source))[0]
    rtc = load_hiprtc(args.hiprtc_dir)
    compat = open(os.path.join(PRELUDE_DIR, "hip_compat.h")).read()
    epilogue = open(os.path.join(PRELUDE_DIR, "hip_epilogue.h")).read()
    lines = extract_prelude(open(source_path).read()).split("\n")
    units = top_level_units(lines)
    unit_of = {i: u for u, members in enumerate(units) for i in members}
    removed = set()

    def text():
        return "\n".join("" if unit_of[i] in removed and not COND.match(l) else l for i, l in enumerate(lines))

    probe = '\nextern "C" __global__ void sl_probe(float* y) { y[threadIdx.x] *= 2.0f; }\n'
    offset = compat.count("\n")
    for _ in range(50):
        result, log = compile_source(rtc, compat + text() + "\n" + epilogue + probe, args.arch)
        if result == 0:
            break
        bad = set()
        for m in re.finditer(r"prelude\.cu:(\d+):\d+: error:", log):
            n = int(m.group(1)) - 1 - offset
            if 0 <= n < len(lines):
                bad.add(unit_of[n])
        if not bad:
            sys.exit("errors outside Slang's prelude (hip_compat.h / hip_epilogue.h):\n" + log[:6000])
        removed |= bad
    else:
        sys.exit("did not converge")

    header = ("// Generated by tools/hip/make-hip-prelude.py from Slang's CUDA prelude (do not edit; edit hip_compat.h / hip_epilogue.h\n"
              f"// and regenerate). {len(removed)} top-level declarations of Slang's prelude that hiprtc rejects are left out.\n"
              "// Slang's prelude: https://github.com/shader-slang/slang, Apache License 2.0 with LLVM Exceptions.\n")
    out = os.path.join(PRELUDE_DIR, "hip_prelude.h")
    with open(out, "w", newline="\n") as f:
        f.write(header + compat + re.sub(r"\n{3,}", "\n\n", text()) + "\n" + epilogue)
    print(f"{out}: {len(removed)} declarations removed")
    for u in sorted(removed):
        first = next((lines[i] for i in units[u] if lines[i].strip()), "")
        print("  -", first.strip()[:110])
    write_index(out)


if __name__ == "__main__":
    main()
