#!/usr/bin/env bash
# ci-step.sh NAME COMMAND [ARGS...] runs one step of the macos.yml `aot` job (#685) or of c-api.yml (#665) and reports it as a check-run annotation, since
# job logs of the public mirror are not readable without a token but annotations are (bench/arm64/read_ci_results.py --aot):
# ::notice title=aot-step NAME with the time it took, or on failure ::error title=aot-step NAME with the exit code, the time and the
# output's trim/AOT warnings, "aot-check:" lines, exceptions and last lines. The command's output still goes to the log.
set -uo pipefail
name="$1"
shift
log="$(mktemp)"
trap 'rm -f "$log"' EXIT
start=$SECONDS
"$@" 2>&1 | tee "$log"
code=${PIPESTATUS[0]}
python3 - "$name" "$code" "$((SECONDS - start))" "$log" <<'PY'
import re, sys
name, code, seconds, path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
lines = open(path, errors="replace").read().splitlines()
def escape(text):
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
summary = f"{name}: {'passed' if code == 0 else f'exit code {code}'} after {seconds // 60} min {seconds % 60} s"
if code == 0:
    print(f"::notice title=aot-step {name}::{escape(summary)}")
    raise SystemExit
pattern = re.compile(r"warning IL\d+|error |aot-check:|c-api-check:|^package:|check failed|expected |Exception|FAIL|code signature|Library not loaded|not valid for use", re.I)
picked = [line for line in lines if pattern.search(line)][:30]
text = "\n".join([summary, "", *[line[:300] for line in picked], "", "last lines:", *[line[:300] for line in lines[-25:]]])
print(f"::error title=aot-step {name}::{escape(text[:12000])}")
PY
exit "$code"
