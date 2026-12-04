#!/usr/bin/env bash
# Starts tools/nightly/when-idle.py --loop detached, for hosts without systemd user units or launchd (containers; #1360,
# docs/nightly-tests.md). Settings come from ~/.config/sharplight/nightly.env (or $SHARPLIGHT_NIGHTLY_ENV). Does nothing when the
# loop already runs (pid file). Run it again after the host restarts.
#   usage: tools/nightly/start-loop.sh <classes, e.g. cuda or cuda,vulkan> [when-idle.py arguments]
set -euo pipefail
# A clean environment like a systemd unit's: an agent session's variables (MGENT_RUN_ID, GIT_CONFIG_*, CUDA_VISIBLE_DEVICES) must
# not leak into a loop that outlives the session.
if [[ -z "${SHARPLIGHT_NIGHTLY_CLEAN_ENV:-}" ]]; then
  exec env -i HOME="$HOME" USER="${USER:-$(id -un)}" LANG="${LANG:-C.UTF-8}" PATH=/usr/local/bin:/usr/bin:/bin \
    SHARPLIGHT_NIGHTLY_CLEAN_ENV=1 ${SHARPLIGHT_NIGHTLY_ENV:+SHARPLIGHT_NIGHTLY_ENV="$SHARPLIGHT_NIGHTLY_ENV"} bash "$0" "$@"
fi
classes="${1:?usage: start-loop.sh <classes> [when-idle.py arguments]}"
shift
env_file="${SHARPLIGHT_NIGHTLY_ENV:-$HOME/.config/sharplight/nightly.env}"
set -a
# shellcheck disable=SC1090
. "$env_file"
set +a
: "${SHARPLIGHT_REPO:?set SHARPLIGHT_REPO in $env_file}"
work="${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/nightly"
mkdir -p "$work"
pid_file="$work/loop-${classes//[,:+]/-}.pid"
if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
  echo "already running: pid $(cat "$pid_file") ($pid_file)"
  exit 0
fi
setsid nohup nice -n 10 python3 "$SHARPLIGHT_REPO/tools/nightly/when-idle.py" --class "$classes" --loop "$@" \
  >> "$work/loop-${classes//[,:+]/-}.out" 2>&1 < /dev/null &
echo $! > "$pid_file"
echo "started: pid $! (log $work/when-idle.log, output $work/loop-${classes//[,:+]/-}.out)"
