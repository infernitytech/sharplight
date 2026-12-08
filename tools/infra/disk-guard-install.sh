#!/usr/bin/env bash
# Installs tools/infra/disk-guard.sh as a per-user LaunchAgent (macOS, no sudo) that runs every 20 minutes, or on
# Linux as a systemd user timer (sharplight-disk-guard.timer, no sudo) that runs hourly by default.
#
#   tools/infra/disk-guard-install.sh [--interval SECONDS] [--uninstall]
#
# The script is copied to ~/.local/share/sharplight/disk-guard/ so the agent keeps working while workspace
# checkouts switch branches; re-run the installer after changing disk-guard.sh. DISK_GUARD_* variables set
# while installing are written into the agent's environment (e.g. DISK_GUARD_NOTIFY_CMD, DISK_GUARD_MIN_FREE_GB).
# Logs: ~/Library/Logs/sharplight-disk-guard/{launchd.log,deleted.log,status,warning} on macOS,
# ~/.local/state/sharplight-disk-guard/{deleted.log,status,warning} and `journalctl --user -u sharplight-disk-guard` on Linux.
# fedora-ws (#2228): DISK_GUARD_MIN_FREE_GB=300 DISK_GUARD_WARN_GB=100 DISK_GUARD_DELETE_MODELS=0 tools/infra/disk-guard-install.sh
set -eu

LABEL=dev.sharplight.disk-guard
INTERVAL=
UNINSTALL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --interval) INTERVAL=$2; shift 2 ;;
        --uninstall) UNINSTALL=1; shift ;;
        *) echo "usage: $0 [--interval SECONDS] [--uninstall]" >&2; exit 2 ;;
    esac
done
DEST="$HOME/.local/share/sharplight/disk-guard"

if [ "$(uname -s)" != Darwin ]; then
    command -v systemctl >/dev/null 2>&1 || { echo "no systemd; use cron: 0 * * * * $(cd "$(dirname "$0")" && pwd)/disk-guard.sh" >&2; exit 1; }
    INTERVAL=${INTERVAL:-3600}
    UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    UNIT=sharplight-disk-guard
    systemctl --user disable --now "$UNIT.timer" 2>/dev/null || true
    if [ "$UNINSTALL" = 1 ]; then
        rm -f "$UNITS/$UNIT.service" "$UNITS/$UNIT.timer"
        systemctl --user daemon-reload
        echo "removed $UNIT.timer"
        exit 0
    fi
    mkdir -p "$DEST" "$UNITS"
    cp "$(dirname "$0")/disk-guard.sh" "$DEST/disk-guard.sh"
    chmod +x "$DEST/disk-guard.sh"
    {
        echo "[Unit]"
        echo "Description=Sharplight disk guard (tools/infra/disk-guard.sh)"
        echo
        echo "[Service]"
        echo "Type=oneshot"
        echo "Nice=10"
        echo "IOSchedulingClass=idle"
        echo "Environment=PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
        env | grep '^DISK_GUARD_' | while IFS='=' read -r k v; do echo "Environment=\"$k=$v\""; done
        echo "ExecStart=/bin/bash $DEST/disk-guard.sh"
    } > "$UNITS/$UNIT.service"
    {
        echo "[Unit]"
        echo "Description=Run the Sharplight disk guard every ${INTERVAL}s"
        echo
        echo "[Timer]"
        echo "OnBootSec=10min"
        echo "OnUnitActiveSec=${INTERVAL}s"
        echo "Persistent=true"
        echo
        echo "[Install]"
        echo "WantedBy=timers.target"
    } > "$UNITS/$UNIT.timer"
    systemctl --user daemon-reload
    systemctl --user enable --now "$UNIT.timer"
    echo "installed $UNIT.timer (every ${INTERVAL}s): $UNITS/$UNIT.{service,timer} -> $DEST/disk-guard.sh"
    exit 0
fi
INTERVAL=${INTERVAL:-1200}

PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOGS="$HOME/Library/Logs/sharplight-disk-guard"
DOMAIN="gui/$(id -u)"

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
if [ "$UNINSTALL" = 1 ]; then
    rm -f "$PLIST"
    echo "removed $LABEL"
    exit 0
fi

mkdir -p "$DEST" "$LOGS" "$HOME/Library/LaunchAgents"
cp "$(dirname "$0")/disk-guard.sh" "$DEST/disk-guard.sh"
chmod +x "$DEST/disk-guard.sh"

xml() { printf '%s' "$1" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g'; }
{
    echo '<?xml version="1.0" encoding="UTF-8"?>'
    echo '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">'
    echo '<plist version="1.0"><dict>'
    echo "<key>Label</key><string>$LABEL</string>"
    echo "<key>ProgramArguments</key><array><string>/bin/bash</string><string>$(xml "$DEST/disk-guard.sh")</string></array>"
    echo "<key>StartInterval</key><integer>$INTERVAL</integer>"
    echo '<key>RunAtLoad</key><true/>'
    echo '<key>LowPriorityIO</key><true/><key>Nice</key><integer>10</integer>'
    echo '<key>EnvironmentVariables</key><dict>'
    echo "<key>PATH</key><string>$(xml "$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin")</string>"
    env | grep '^DISK_GUARD_' | while IFS='=' read -r k v; do
        echo "<key>$k</key><string>$(xml "$v")</string>"
    done
    echo '</dict>'
    echo "<key>StandardOutPath</key><string>$(xml "$LOGS/launchd.log")</string>"
    echo "<key>StandardErrorPath</key><string>$(xml "$LOGS/launchd.log")</string>"
    echo '</dict></plist>'
} > "$PLIST"
plutil -lint "$PLIST" >/dev/null
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "installed $LABEL (every ${INTERVAL}s): $PLIST -> $DEST/disk-guard.sh; logs in $LOGS"
