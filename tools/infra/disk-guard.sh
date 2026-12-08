#!/usr/bin/env bash
# disk-guard.sh — keeps a shared build / test machine (macOS first, Linux works too) from filling its disk.
#
# Every run:
#   1. always removes leftovers nobody holds open and older than DISK_GUARD_TEMP_AGE_MIN (default 120 min):
#      Metal's com.apple.gpuarchiver work dirs (per process name under $(getconf DARWIN_USER_CACHE_DIR)),
#      temporary archive-*.metallib files of the Sharplight cache, Sharplight test temp files / dirs in $TMPDIR
#      and /tmp, and issue scratch dirs (/tmp/i123, ~/scratch/i123, ~/scratch/1402, ...) older than DISK_GUARD_SCRATCH_AGE_H (24 h);
#      on Linux also half-finished Hugging Face downloads (*.incomplete) older than a day and, when podman is installed,
#      anonymous podman volumes no container uses and older than a day (test databases' leftovers, #2228) plus dangling images;
#   2. below DISK_GUARD_MIN_FREE_GB (40) free: bin/obj older than a day in workspace slots without a running
#      process, download cache entries older than a day (NuGet http-cache, pip, uv, npm, Homebrew; the restored
#      ~/.nuget/packages stay), scratch dirs older than DISK_GUARD_LOW_SCRATCH_AGE_H (6 h), then whole model entries (a folder or
#      file one level below a category dir of ~/models, or a models--* repo of the HF hub cache), least recently
#      used first, never one named in the keep list, never one used in the last DISK_GUARD_MODEL_IDLE_DAYS (3) days
#      (DISK_GUARD_DELETE_MODELS=0 turns this last step off, as on fedora-ws, whose nightly cpu run reads ~/models);
#   3. below DISK_GUARD_WARN_GB (15) free: writes a warning to stderr and to $STATE/warning (removed again once
#      there is room), and runs DISK_GUARD_NOTIFY_CMD with the message as its argument when that is set.
# $STATE/status always holds the last run's free space; $STATE/deleted.log lists every deletion with its size.
#
# Usage: disk-guard.sh [--dry-run]      (install: tools/infra/disk-guard-install.sh — a LaunchAgent on macOS,
#                                        a systemd user timer on Linux)
# Environment (all optional):
#   DISK_GUARD_MIN_FREE_GB, DISK_GUARD_WARN_GB, DISK_GUARD_TEMP_AGE_MIN, DISK_GUARD_SCRATCH_AGE_H,
#   DISK_GUARD_LOW_SCRATCH_AGE_H, DISK_GUARD_MODEL_IDLE_DAYS, DISK_GUARD_DELETE_MODELS (1),
#   DISK_GUARD_PODMAN       1 (default where podman exists) prunes unused anonymous volumes and dangling images, 0 skips
#   DISK_GUARD_WORKSPACES   colon-separated roots holding workspace slots (default ~/.multiclaude/workspaces and
#                           ~/scratch/nightly, the nightly runs' worktrees: tools/nightly/run.py, #1366)
#   DISK_GUARD_MODEL_DIRS   colon-separated model roots (default ~/models)
#   DISK_GUARD_HF_CACHE     HF hub cache (default ${HF_HOME:-~/.cache/huggingface}/hub)
#   DISK_GUARD_SCRATCH_DIRS colon-separated scratch roots (default ~/scratch:/tmp)
#   DISK_GUARD_DOWNLOAD_CACHES colon-separated download caches whose top-level entries may go (default NuGet
#                           http-cache, pip, uv, npm _cacache and Homebrew caches; see below)
#   DISK_GUARD_KEEP         keep list: one path or shell glob per line, # comments (default ~/.config/sharplight/disk-guard-keep.txt)
#   DISK_GUARD_STATE        state / log dir (default ~/Library/Logs/sharplight-disk-guard, ~/.local/state/sharplight-disk-guard on Linux)
#   DISK_GUARD_NOTIFY_CMD   command run with the warning text below DISK_GUARD_WARN_GB
#   DISK_GUARD_DRY_RUN=1    same as --dry-run: only log what would be deleted

set -u
export LC_ALL=C

DRY_RUN=${DISK_GUARD_DRY_RUN:-0}
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help) sed -n '2,37p' "$0"; exit 0 ;;
        *) echo "disk-guard: unknown argument $arg" >&2; exit 2 ;;
    esac
done

MIN_FREE_GB=${DISK_GUARD_MIN_FREE_GB:-40}
WARN_GB=${DISK_GUARD_WARN_GB:-15}
TEMP_AGE_MIN=${DISK_GUARD_TEMP_AGE_MIN:-120}
SCRATCH_AGE_H=${DISK_GUARD_SCRATCH_AGE_H:-24}
LOW_SCRATCH_AGE_H=${DISK_GUARD_LOW_SCRATCH_AGE_H:-6}
MODEL_IDLE_DAYS=${DISK_GUARD_MODEL_IDLE_DAYS:-3}
DELETE_MODELS=${DISK_GUARD_DELETE_MODELS:-1}
PODMAN=${DISK_GUARD_PODMAN:-1}
command -v podman >/dev/null 2>&1 || PODMAN=0
WORKSPACES=${DISK_GUARD_WORKSPACES:-$HOME/.multiclaude/workspaces:$HOME/scratch/nightly}
MODEL_DIRS=${DISK_GUARD_MODEL_DIRS:-$HOME/models}
HF_CACHE=${DISK_GUARD_HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
SCRATCH_DIRS=${DISK_GUARD_SCRATCH_DIRS:-$HOME/scratch:/tmp}
# Re-downloadable only: never ~/.nuget/packages (builds read it) or the HF hub cache (models, handled below).
DEFAULT_DOWNLOAD_CACHES=$HOME/.local/share/NuGet/http-cache:$HOME/.local/share/NuGet/v3-cache:$HOME/.npm/_cacache:$HOME/.cache/uv:$HOME/.cache/pip
[ "$(uname -s)" = Darwin ] && DEFAULT_DOWNLOAD_CACHES=$DEFAULT_DOWNLOAD_CACHES:$HOME/Library/Caches/pip:$HOME/Library/Caches/Homebrew
DOWNLOAD_CACHES=${DISK_GUARD_DOWNLOAD_CACHES:-$DEFAULT_DOWNLOAD_CACHES}
KEEP_FILE=${DISK_GUARD_KEEP:-$HOME/.config/sharplight/disk-guard-keep.txt}
if [ "$(uname -s)" = Darwin ]; then
    STATE=${DISK_GUARD_STATE:-$HOME/Library/Logs/sharplight-disk-guard}
    USER_CACHE=$(getconf DARWIN_USER_CACHE_DIR 2>/dev/null || true)
    SL_CACHE=${SHARPLIGHT_HOME:+$SHARPLIGHT_HOME/cache}
    SL_CACHE=${SL_CACHE:-$HOME/Library/Caches/sharplight}
else
    STATE=${DISK_GUARD_STATE:-$HOME/.local/state/sharplight-disk-guard}
    USER_CACHE=
    SL_CACHE=${SHARPLIGHT_HOME:+$SHARPLIGHT_HOME/cache}
    SL_CACHE=${SL_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/sharplight}
fi
# GNU find needs the regex dialect named (BSD find's -regex is basic by default and has no -regextype).
if find /dev/null -regextype posix-basic -name x >/dev/null 2>&1; then REGEX_OPTS=(-regextype posix-basic); else REGEX_OPTS=(); fi
TMP_ROOT=${TMPDIR:-}
[ -z "$TMP_ROOT" ] && [ "$(uname -s)" = Darwin ] && TMP_ROOT=$(getconf DARWIN_USER_TEMP_DIR 2>/dev/null || true)
TMP_ROOT=${TMP_ROOT:-/tmp}
TMP_ROOT=${TMP_ROOT%/}

mkdir -p "$STATE"
LOG="$STATE/deleted.log"
WORK=$(mktemp -d "${TMP_ROOT}/disk-guard.XXXXXX") || exit 1
trap 'rm -rf "$WORK"' EXIT

log() { printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$*" >&2; }

# Free space in KiB of the file system holding $HOME (the data volume on macOS).
free_kb() { df -Pk "$HOME" | awk 'NR==2 {print $4}'; }
free_gb() { echo $(( $(free_kb) / 1048576 )); }

# One lsof call per run: every path any of this user's processes holds open, plus their working directories.
# lsof prints /private/tmp and /private/var where the paths below say /tmp and /var, so that prefix is dropped.
lsof -n -w -u "$(id -u)" -Fn 2>/dev/null | sed -n 's/^n//p' | sed -E 's#^/private/(tmp|var|etc)(/|$)#/\1\2#' | sort -u > "$WORK/open"
OPEN_COUNT=$(wc -l < "$WORK/open")
if [ "$OPEN_COUNT" -lt 10 ]; then
    # lsof failed or is missing: without it nothing is known to be unused, so delete nothing this run.
    log "lsof returned $OPEN_COUNT paths; skipping all deletions this run"
    DRY_RUN=1
fi

# True when any open path is $1 or lies below it.
held() {
    local p=${1%/}
    awk -v p="$p" 'index($0, p) == 1 && (length($0) == length(p) || substr($0, length(p) + 1, 1) == "/") { found = 1; exit } END { exit !found }' "$WORK/open"
}

# Keep list: absolute paths or globs (~ expanded); an entry protects itself, everything below it, and the
# folder holding it (keeping one model file keeps its model entry).
KEEP=()
if [ -f "$KEEP_FILE" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}
        line=$(printf '%s' "$line" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
        [ -z "$line" ] && continue
        KEEP+=("${line/#\~/$HOME}")
    done < "$KEEP_FILE"
fi

kept() {
    local p=${1%/} k
    for k in ${KEEP[@]+"${KEEP[@]}"}; do
        k=${k%/}
        [ -z "$k" ] && continue
        # shellcheck disable=SC2053
        if [[ $p == $k || $p == $k/* || $k == "$p"/* ]]; then return 0; fi
    done
    return 1
}

FREED_KB=0
remove() { # remove <path> <reason>
    local p=$1 reason=$2 kb
    [ -e "$p" ] || [ -L "$p" ] || return 0
    if kept "$p"; then return 0; fi
    if held "$p"; then return 0; fi
    kb=$(du -sk "$p" 2>/dev/null | awk '{print $1}')
    kb=${kb:-0}
    if [ "$DRY_RUN" = 1 ]; then
        printf '%s would-delete %8d KiB %s (%s)\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$kb" "$p" "$reason" >> "$LOG"
        return 0
    fi
    if rm -rf -- "$p" 2>/dev/null; then
        FREED_KB=$((FREED_KB + kb))
        printf '%s deleted %8d KiB %s (%s)\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$kb" "$p" "$reason" >> "$LOG"
    fi
}

# Runs remove on every NUL-separated path read from stdin.
remove_all() { local p; while IFS= read -r -d '' p; do remove "$p" "$1"; done; }

# find -H: /tmp is a symlink on macOS.
# Top-level entries of a temp dir that Sharplight's tests and tools create (prefixes from Path.GetTempPath()
# callers, empty 6-character dirs (mkdtemp-style names), GUID names, model copies).
temp_entries() { # temp_entries <dir> <age-min>
    [ -d "$1" ] || return 0
    find -H "$1" ${REGEX_OPTS[@]+"${REGEX_OPTS[@]}"} -mindepth 1 -maxdepth 1 -user "$(id -u)" -mmin +"$2" \( \
        -name 'sl-*' -o -name 'sl[a-z]*-*' -o -name 'sharplight-*' -o -name 'studio-*' -o -name '*-tests' -o -name '*-tests-*' \
        -o -name 'imatrix-*' -o -name 'modelfeed-*' -o -name '*.slm' -o -name '*.slm.tmp' -o -name '*.gguf' -o -name '*.safetensors' \
        -o -name 'tmp*.tmp' -o -name 'archive-*.metallib' \
        -o -regex '.*/[0-9a-f]\{32\}' -o \( -regex '.*/[A-Za-z0-9]\{6\}' -empty \) \
        \) -print0 2>/dev/null
}

# Issue scratch dirs: i123, s123, rv123, td123, t123-x, a123, 1402, 1402-build.log, ... and *-issue-123.tar.gz downloads.
scratch_entries() { # scratch_entries <dir> <age-hours>
    [ -d "$1" ] || return 0
    find -H "$1" ${REGEX_OPTS[@]+"${REGEX_OPTS[@]}"} -mindepth 1 -maxdepth 1 -user "$(id -u)" -mmin +$(( $2 * 60 )) \( \
        -regex '.*/[a-z]\{1,3\}[0-9]\{2,5\}' -o -regex '.*/[a-z]\{1,3\}[0-9]\{2,5\}[-_.][^/]*' \
        -o -regex '.*/[0-9]\{3,5\}' -o -regex '.*/[0-9]\{3,5\}[-_.][^/]*' -o -name '*-issue-*.tar.gz' \
        \) -print0 2>/dev/null
}

start_kb=$(free_kb)

# ---- 1. always -------------------------------------------------------------------------------------------
if [ -n "$USER_CACHE" ] && [ -d "$USER_CACHE" ]; then
    # Metal keeps gpuarchiver work dirs per process name: <cache>/com.apple.gpuarchiver and <cache>/<bundle id>/com.apple.gpuarchiver.
    for dir in "$USER_CACHE"/com.apple.gpuarchiver "$USER_CACHE"/*/com.apple.gpuarchiver; do
        [ -d "$dir" ] || continue
        remove_all gpuarchiver < <(find "$dir" -mindepth 1 -maxdepth 1 -mmin +"$TEMP_AGE_MIN" -print0 2>/dev/null)
    done
fi
if [ -d "$SL_CACHE" ]; then
    remove_all temp-metallib < <(find "$SL_CACHE" -maxdepth 3 -type f -name 'archive-*.metallib' -mmin +"$TEMP_AGE_MIN" -print0 2>/dev/null)
fi
remove_all test-temp < <(temp_entries "$TMP_ROOT" "$TEMP_AGE_MIN")
if [ "$TMP_ROOT" != /tmp ] && [ "$TMP_ROOT" != /private/tmp ]; then remove_all test-temp < <(temp_entries /tmp "$TEMP_AGE_MIN"); fi
IFS=: read -r -a scratch_roots <<< "$SCRATCH_DIRS"
for s in "${scratch_roots[@]}"; do remove_all scratch < <(scratch_entries "$s" "$SCRATCH_AGE_H"); done
# Half-finished downloads of the HF hub cache and of models fetched with --local-dir (<model>/.cache/huggingface/download).
remove_all partial-download < <(find "$HF_CACHE" -mindepth 3 -maxdepth 3 -type f -name '*.incomplete' -mtime +1 -print0 2>/dev/null)
IFS=: read -r -a model_roots <<< "$MODEL_DIRS"
for m in "${model_roots[@]}"; do
    [ -d "$m" ] && remove_all partial-download < <(find "$m" -mindepth 3 -maxdepth 8 -type f -path '*/.cache/huggingface/download/*' -name '*.incomplete' -mtime +1 -print0 2>/dev/null)
done
# Podman: anonymous volumes (64-hex names) that no container uses, older than a day — the Testcontainers / pgvector
# databases of test runs (#2228: 140 of them held 34 GB on fedora-ws) — and dangling images. Named volumes stay.
if [ "$PODMAN" = 1 ]; then
    day_ago=$(( $(date +%s) - 86400 ))
    podman volume ls -q --filter dangling=true 2>/dev/null | grep -E '^[0-9a-f]{64}$' | while IFS= read -r v; do
        created=$(podman volume inspect --format '{{.CreatedAt.Unix}}' "$v" 2>/dev/null)
        [ -n "$created" ] && [ "$created" -lt "$day_ago" ] || continue
        mp=$(podman volume inspect --format '{{.Mountpoint}}' "$v" 2>/dev/null)
        kb=$(du -sk "$mp" 2>/dev/null | awk '{print $1}')
        if [ "$DRY_RUN" = 1 ]; then
            printf '%s would-delete %8d KiB podman-volume:%s (podman-volume)\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "${kb:-0}" "$v" >> "$LOG"
        elif podman volume rm "$v" >/dev/null 2>&1; then
            printf '%s deleted %8d KiB podman-volume:%s (podman-volume)\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "${kb:-0}" "$v" >> "$LOG"
        fi
    done
    [ "$DRY_RUN" = 1 ] || podman image prune -f >/dev/null 2>&1 || true
fi

# ---- 2. below the free-space target ----------------------------------------------------------------------
below_target() { [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; }

if below_target; then
    log "$(free_gb) GB free < $MIN_FREE_GB GB: removing old build outputs, scratch and models"
    # Slots with a running process (any open file or working directory inside) are left alone.
    IFS=: read -r -a ws_roots <<< "$WORKSPACES"
    for root in "${ws_roots[@]}"; do
        [ -d "$root" ] || continue
        # A slot is a directory holding git checkouts: <root>/<project>/<slot>/<repo>/.git or <root>/<slot>/<repo>/.git.
        find "$root" -mindepth 2 -maxdepth 4 -name .git -prune -print 2>/dev/null | sed 's|/[^/]*/\.git$||' | sort -u > "$WORK/slots"
        while IFS= read -r slot; do
            held "$slot" && continue
            while IFS= read -r -d '' d; do
                # Only build outputs of a project (a *.csproj / *.fsproj beside it), never a tool's bin dir.
                if ls "$(dirname "$d")"/*.??proj >/dev/null 2>&1; then remove "$d" build-output; fi
            done < <(find "$slot" -mindepth 2 -maxdepth 6 -type d \( -name bin -o -name obj \) -mtime +1 -prune \
                -not -path '*/node_modules/*' -not -path '*/.git/*' -print0 2>/dev/null)
        done < "$WORK/slots"
    done
    if below_target; then
        # Download caches (#1560: NuGet's http-cache alone held 1.5 GB): top-level entries untouched for a day.
        IFS=: read -r -a cache_roots <<< "$DOWNLOAD_CACHES"
        for c in "${cache_roots[@]}"; do
            [ -d "$c" ] || continue
            remove_all download-cache < <(find "$c" -mindepth 1 -maxdepth 1 -user "$(id -u)" -mtime +1 -print0 2>/dev/null)
        done
    fi
    if below_target; then
        for s in "${scratch_roots[@]}"; do remove_all scratch-low < <(scratch_entries "$s" "$LOW_SCRATCH_AGE_H"); done
    fi

    if [ "$DELETE_MODELS" = 1 ] && below_target; then
        # Model entries with the newest access time of any file inside, oldest first.
        : > "$WORK/models"
        for m in "${model_roots[@]}"; do
            [ -d "$m" ] || continue
            find "$m" -mindepth 2 -maxdepth 2 -print0 2>/dev/null >> "$WORK/models"
        done
        [ -d "$HF_CACHE" ] && find "$HF_CACHE" -mindepth 1 -maxdepth 1 -name 'models--*' -print0 2>/dev/null >> "$WORK/models"
        idle_cutoff=$(( $(date +%s) - MODEL_IDLE_DAYS * 86400 ))
        while IFS= read -r -d '' e; do
            kept "$e" && continue
            if [ "$(uname -s)" = Darwin ]; then
                newest=$(find "$e" -type f -exec stat -f '%a' {} + 2>/dev/null | sort -n | tail -1)
            else
                newest=$(find "$e" -type f -printf '%A@\n' 2>/dev/null | sort -n | tail -1)
            fi
            newest=${newest%%.*}
            [ -z "$newest" ] && continue
            [ "$newest" -gt "$idle_cutoff" ] && continue
            printf '%s\t%s\n' "$newest" "$e"
        done < "$WORK/models" | sort -n > "$WORK/lru"
        while IFS=$'\t' read -r _ e; do
            below_target || break
            remove "$e" "model-lru"
        done < "$WORK/lru"
    fi
fi

# ---- 3. report -------------------------------------------------------------------------------------------
now_gb=$(free_gb)
freed_mb=$(( FREED_KB / 1024 ))
{
    echo "time=$(date '+%Y-%m-%dT%H:%M:%S%z')"
    echo "free_gb=$now_gb"
    echo "free_gb_before=$(( start_kb / 1048576 ))"
    echo "freed_mb=$freed_mb"
    echo "min_free_gb=$MIN_FREE_GB"
    echo "warn_gb=$WARN_GB"
    echo "dry_run=$DRY_RUN"
} > "$STATE/status"

if [ "$now_gb" -lt "$WARN_GB" ]; then
    msg="disk-guard: only ${now_gb} GB free on $(df -P "$HOME" | awk 'NR==2 {print $6}') after cleanup (freed ${freed_mb} MB; warning level ${WARN_GB} GB). Delete large models / scratch by hand; see $LOG."
    log "$msg"
    printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$msg" > "$STATE/warning"
    if [ -n "${DISK_GUARD_NOTIFY_CMD:-}" ]; then
        # Notify once per hour at most.
        if [ ! -f "$STATE/notified" ] || [ -n "$(find "$STATE/notified" -mmin +60 2>/dev/null)" ]; then
            sh -c "$DISK_GUARD_NOTIFY_CMD \"\$1\"" disk-guard "$msg" >&2 && touch "$STATE/notified"
        fi
    fi
else
    rm -f "$STATE/warning" "$STATE/notified"
fi
log "free ${now_gb} GB (was $(( start_kb / 1048576 )) GB), freed ${freed_mb} MB$([ "$DRY_RUN" = 1 ] && echo ' (dry run)')"
exit 0
