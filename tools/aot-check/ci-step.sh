#!/usr/bin/env bash
# ci-step.sh NAME COMMAND [ARGS...] runs one step of the macos.yml `aot` job (#685) or of c-api.yml (#665) and reports it as a check-run annotation, since
# job logs of the public mirror are not readable without a token but annotations are (bench/arm64/read_ci_results.py --aot):
# ::notice title=aot-step NAME with the time it took (and the step's "package:" / "c-api-check:" / "aot-check:" report lines), or on failure ::error title=aot-step NAME with the exit code, the time and the
# output's trim/AOT warnings, "aot-check:" lines, exceptions and last lines. The command's output still goes to the log.
set -uo pipefail
name="$1"
shift
log="$(mktemp)"
trap 'rm -f "$log"' EXIT
start=$SECONDS
"$@" 2>&1 | tee "$log"
code=${PIPESTATUS[0]}
# Windows runners (Git Bash) have `python`; their `python3` may be the Microsoft Store alias, which runs nothing.
python=python3
if ! python3 -c '' > /dev/null 2>&1; then python=python; fi
# ... and a native Python there does not read MSYS paths such as /tmp/tmp.XXXX.
log_arg="$log"
if command -v cygpath > /dev/null; then log_arg="$(cygpath -m "$log")"; fi
"$python" - "$name" "$code" "$((SECONDS - start))" "$log_arg" <<'PY'
import re, sys
name, code, seconds, path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
lines = open(path, errors="replace").read().splitlines()
def escape(text):
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
summary = f"{name}: {'passed' if code == 0 else f'exit code {code}'} after {seconds // 60} min {seconds % 60} s"
if code == 0:
    # A passing step's own report (package.sh: glibc floor, DLL imports, the package's files; #696; cli.sh: the AVX-512 companion, #750;
    # Sharplight.AndroidCheck: CPU, memory, LLM text, ONNX outputs, #1004) goes along.
    report = [line[:300] for line in lines if line.startswith(("package: ", "package:   ", "c-api-check: ", "aot-check: ", "android-check: "))][:60]
    print(f"::notice title=aot-step {name}::{escape(chr(10).join([summary, *report])[:12000])}")
    raise SystemExit
pattern = re.compile(r"warning IL\d+|error |aot-check:|c-api-check:|^package:|check failed|expected |Exception|FAIL|code signature|Library not loaded|not valid for use|is not available", re.I)
picked = [line for line in lines if pattern.search(line)][:30]
text = "\n".join([summary, "", *[line[:300] for line in picked], "", "last lines:", *[line[:300] for line in lines[-25:]]])
print(f"::error title=aot-step {name}::{escape(text[:12000])}")
PY
exit "$code"
