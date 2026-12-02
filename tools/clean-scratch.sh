#!/usr/bin/env bash
# Deletes scratch outputs of tests, benches and agents (#1049, CLAUDE.md "Scratch space"). Linux and macOS; safe to run from cron / launchd.
#
#   tools/clean-scratch.sh [--days N] [--dry-run] [--bin-obj DIR]...
#
# - $SHARPLIGHT_SCRATCH/tests/<pid>: folders of test processes that are no longer running (TestScratch deletes its own at exit).
# - $SHARPLIGHT_SCRATCH/*: anything else not modified for N days (default 2).
# - Legacy leftovers of tests that wrote straight into the temp folder: sharplight-*, sl-*, tmp*.slm / *.gguf in $TMPDIR and /tmp,
#   owned by this user and not modified for N days.
# - --bin-obj DIR: the bin/ and obj/ folders of the .csproj projects below DIR (e.g. a finished agent workspace), whatever their age.
# The scratch root is $SHARPLIGHT_SCRATCH, default /tmp/sharplight (as tests/Shared/TestScratch.cs). Prints what it deletes and the bytes freed.
set -euo pipefail

days=2
dry=0
bin_obj=()
while [ $# -gt 0 ]; do
  case "$1" in
    --days) days="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    --bin-obj) bin_obj+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

root="${SHARPLIGHT_SCRATCH:-${SHARPLIGHT_WORK:-/tmp/sharplight}}"
freed=0

size_kb() { du -sk "$1" 2>/dev/null | awk '{print $1}' || echo 0; }

remove() {
  local path="$1" kb
  [ -e "$path" ] || return 0
  kb=$(size_kb "$path")
  kb=${kb:-0}
  echo "$([ $dry = 1 ] && echo would\ delete || echo delete) $path ($((kb / 1024)) MB)"
  if [ $dry = 0 ]; then
    if ! rm -rf -- "$path" 2>/dev/null; then
      # Read-only folders (Go / NuGet caches copied into scratch) need write permission first.
      chmod -R u+w -- "$path" 2>/dev/null || true
      rm -rf -- "$path" 2>/dev/null || echo "  could not delete $path" >&2
    fi
  fi
  freed=$((freed + kb))
}

if [ -d "$root/tests" ]; then
  for dir in "$root"/tests/*/; do
    [ -d "$dir" ] || continue
    pid=$(basename "$dir")
    case "$pid" in *[!0-9]*) continue ;; esac
    kill -0 "$pid" 2>/dev/null || [ "$(ps -o pid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$pid" ] || remove "${dir%/}"
  done
fi

if [ -d "$root" ]; then
  while IFS= read -r -d '' entry; do
    remove "$entry"
  done < <(find "$root" -mindepth 1 -maxdepth 1 ! -name tests -mmin +"$((days * 1440))" -print0 2>/dev/null)
fi

temps=()
for t in "${TMPDIR:-}" /tmp; do
  [ -n "$t" ] && [ -d "$t" ] || continue
  t="${t%/}"
  [ "$t" = "${root%/}" ] && continue
  case " ${temps[*]-} " in *" $t "*) continue ;; esac
  temps+=("$t")
done
for t in "${temps[@]-}"; do
  [ -n "$t" ] || continue
  while IFS= read -r -d '' entry; do
    [ "$entry" = "${root%/}" ] && continue
    remove "$entry"
  done < <(find "$t" -mindepth 1 -maxdepth 1 -user "$(id -u)" \( -name 'sharplight-*' -o -name 'sl-*' -o -name 'tmp*.slm' -o -name 'tmp*.gguf' \) \
             -mmin +"$((days * 1440))" -print0 2>/dev/null)
done

for dir in "${bin_obj[@]-}"; do
  [ -n "$dir" ] && [ -d "$dir" ] || continue
  while IFS= read -r -d '' project; do
    p=$(dirname "$project")
    remove "$p/bin"
    remove "$p/obj"
  done < <(find "$dir" -name '*.csproj' -not -path '*/bin/*' -not -path '*/obj/*' -print0 2>/dev/null)
done

echo "$([ $dry = 1 ] && echo would\ free || echo freed) $((freed / 1024)) MB"
