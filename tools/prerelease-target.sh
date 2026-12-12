#!/usr/bin/env bash
# Picks the feed and the package version of a prerelease.yml run (#1061, #1261, docs/releasing.md "Prerelease feed"), and of
# c-api.yml's Sharplight.Native alpha (#1265: its green push runs of main call it as EVENT_NAME=workflow_run, with NUGET_INDEX of
# sharplight.native; the recheck of that alpha runs in prerelease.yml's job nuget-org-relay since #1386).
#
#   workflow_run (a green CI push run of main)  → nuget.org, 0.6.0-alpha.<height>, when the daily alpha is due (below); otherwise
#                                                 skip (nothing packed; a failed lookup only warns, the next green run tries again).
#                                                 Until #2993 every such run also went to GitHub Packages with nbgv's version.
#   schedule (fallback) / workflow_dispatch with publish-nuget-org → nuget.org, 0.6.0-alpha.<height>
#   workflow_dispatch without it                → no feed (pack only: a dry run whose artifact holds the nuget.org packages)
#
# The daily nuget.org alpha (#1261) is event-driven: GitHub's cron on this repository starts many hours late or not at all
# (docs/releasing.md), so the first green CI push run of main publishes it. It is due when nuget.org has no prerelease of the
# package published in the last NUGET_MIN_AGE_HOURS (20, so the daily time does not drift later every day) and does not have this
# height's version yet. The schedule (a fallback) follows the same rule; a manual run publishes whenever the version is new.
#
# nuget.org versions are permanent and listed, so they get a clean ordered SemVer 2 prerelease: <major.minor>.0-<tag>.<height>
# sorts above every 0.3.x and below 0.6.0 and every later 0.6.N release. nbgv's own form 0.6.<height>-alpha.g<commit>
# would sort above the release branch's 0.6.N for N < height, so it is never published.
#
# Usage:
#   tools/prerelease-target.sh            pick the target (job pack)
#   tools/prerelease-target.sh recheck    right before the nuget.org push (jobs publish-nuget-org / nuget-org-relay): is NUGET_VERSION still due?
#                                         Another run may have published since this one's pack job decided; nuget.org lists a push
#                                         only minutes later, so RECENT_PUBLICATION (non-empty: the job URL of another run's
#                                         successful push in the last NUGET_MIN_AGE_HOURS, from the GitHub API) also means "not due"
#                                         for workflow_run / schedule. Output publish=true|false, note=...
#
# Input (environment): EVENT_NAME, REF (github.ref), PUBLISH_NUGET_ORG (dispatch input, true/false), MAJOR_MINOR, HEIGHT,
# PRERELEASE (nbgv PrereleaseVersion, "-alpha"), NBGV_VERSION (nbgv NuGetPackageVersion), NUGET_INDEX (flat-container index of
# the package, default Sharplight's; "none" skips every nuget.org lookup), NUGET_REGISTRATION (registration index with the publish
# times, default derived from NUGET_INDEX's package id), NUGET_MIN_AGE_HOURS (20), NOW (epoch seconds, for dry runs), NUGET_VERSION
# (recheck only). file:// URLs work for both indexes (dry runs). Output: feed=nuget.org|none, version=..., skip=true|false,
# nuget_org=true|false (this run publishes nuget_version to nuget.org), nuget_version=..., note=... as key=value lines on stdout
# and, under GitHub Actions, in $GITHUB_OUTPUT.
set -euo pipefail

MODE=${1:-target}
: "${EVENT_NAME:?}"
REF=${REF:-refs/heads/main}
PRERELEASE=${PRERELEASE:-}
NUGET_INDEX=${NUGET_INDEX:-https://api.nuget.org/v3-flatcontainer/sharplight/index.json}
NUGET_MIN_AGE_HOURS=${NUGET_MIN_AGE_HOURS:-20}
if [[ -z ${NUGET_REGISTRATION:-} && $NUGET_INDEX != none ]]; then
  package_id=$(basename "$(dirname "$NUGET_INDEX")")
  NUGET_REGISTRATION=https://api.nuget.org/v3/registration5-gz-semver2/$package_id/index.json
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

clean_version() {
  local tag=${PRERELEASE#-}
  if ! [[ $tag =~ ^[a-z]+$ ]]; then
    echo "::error::no plain prerelease tag such as -alpha in nbgv's version (PrereleaseVersion '$PRERELEASE'; main's version.json must have one, and release/* refs are public releases)" >&2
    return 1
  fi
  if ! [[ $MAJOR_MINOR =~ ^[0-9]+\.[0-9]+$ && $HEIGHT =~ ^[0-9]+$ ]]; then
    echo "::error::unexpected nbgv output (MajorMinorVersion '$MAJOR_MINOR', VersionHeight '$HEIGHT')" >&2
    return 1
  fi
  echo "$MAJOR_MINOR.0-$tag.$HEIGHT"
}

# fetch <url> <file>: 0 = found, 2 = 404 (no such package yet), 1 = any other failure.
fetch() {
  local status
  status=$(curl -sS --compressed -o "$2" -w '%{http_code}' "$1") || return 1
  case "$status" in
    200 | 000) [[ -s $2 ]] && return 0 || return 1 ;; # 000: file:// URL
    404) return 2 ;;
    *) echo "::error::nuget.org lookup $1 failed (HTTP $status)" >&2; return 1 ;;
  esac
}

# nuget_due <version> <daily|version>: prints the reason, returns 0 = publish, 3 = not due, 1 = lookup failed.
# daily: the version is new and nuget.org has no listed prerelease from the last NUGET_MIN_AGE_HOURS. version: the version is new.
nuget_due() {
  local version=$1 rule=$2 rc=0
  if [[ $NUGET_INDEX == none ]]; then echo "nuget.org lookup disabled (NUGET_INDEX=none)"; return 0; fi
  fetch "$NUGET_INDEX" "$tmp/index.json" || rc=$?
  if ((rc == 1)); then return 1; fi
  if ((rc == 0)) && python3 -c 'import json,sys; sys.exit(0 if sys.argv[1].lower() in json.load(open(sys.argv[2]))["versions"] else 1)' \
      "$version" "$tmp/index.json"; then
    echo "$version is on nuget.org already (no main commit since that publication)"
    return 3
  fi
  if [[ $rule == version || $rc == 2 ]]; then echo "$version is not on nuget.org yet"; return 0; fi
  rc=0
  fetch "$NUGET_REGISTRATION" "$tmp/registration.json" || rc=$?
  if ((rc == 1)); then return 1; fi
  if ((rc == 2)); then echo "the package has no registration on nuget.org yet"; return 0; fi
  # Registration pages above 128 versions are not inlined: fetch them (gzip-encoded). Unlisted versions have the published date 1900-01-01.
  python3 - "$tmp/registration.json" "$version" "$NUGET_MIN_AGE_HOURS" "${NOW:-}" <<'EOF'
import gzip, json, sys, time, urllib.request
from datetime import datetime
path, version, min_age_hours, now = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
now = float(now) if now else time.time()
newest = None
for page in json.load(open(path))["items"]:
    if "items" not in page:
        # registration5-gz pages are served gzip-encoded whatever the request says; urllib does not decode them.
        with urllib.request.urlopen(page["@id"]) as response:
            body = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            page = json.loads(body)
    for leaf in page["items"]:
        entry = leaf["catalogEntry"]
        published = datetime.fromisoformat(entry["published"].replace("Z", "+00:00")).timestamp()
        if "-" in entry["version"] and published > 0 and entry.get("listed", True) and (newest is None or published > newest[1]):
            newest = (entry["version"], published)
if newest is None:
    print(f"{version}: no listed prerelease on nuget.org yet")
    sys.exit(0)
age = (now - newest[1]) / 3600
if age < min_age_hours:
    print(f"{version} not due: the newest alpha {newest[0]} was published {age:.1f} h ago (fewer than {min_age_hours:g} h)")
    sys.exit(3)
print(f"{version} is due: the newest alpha {newest[0]} was published {age:.1f} h ago")
EOF
}

emit() {
  echo "$1"
  if [[ -n ${GITHUB_OUTPUT:-} ]]; then echo "$1" >> "$GITHUB_OUTPUT"; fi
}

if [[ $MODE == recheck ]]; then
  : "${NUGET_VERSION:?}"
  rule=daily
  [[ $EVENT_NAME == workflow_dispatch ]] && rule=version
  rc=0
  if [[ $rule == daily && -n ${RECENT_PUBLICATION:-} ]]; then
    note="$NUGET_VERSION not due: another run pushed to nuget.org in the last $NUGET_MIN_AGE_HOURS h ($RECENT_PUBLICATION)"
    rc=3
  else
    note=$(nuget_due "$NUGET_VERSION" "$rule") || rc=$?
  fi
  echo "$note" >&2
  case $rc in
    0) emit "publish=true" ;;
    3) emit "publish=false" ;;
    *) echo "::error::nuget.org lookup failed; not publishing $NUGET_VERSION" >&2; exit 1 ;;
  esac
  emit "note=$note"
  exit 0
fi

: "${MAJOR_MINOR:?}" "${HEIGHT:?}" "${NBGV_VERSION:?}"
skip=false
nuget_org=false
nuget_version=
note=
case "$EVENT_NAME" in
  workflow_run)
    # Runs after every green CI push run of main: a failure here only warns and leaves the alpha to the next green run.
    feed=nuget.org
    skip=true
    version=$NBGV_VERSION
    if [[ $REF != refs/heads/main ]]; then
      note="not main ($REF): no nuget.org alpha"
    elif ! nuget_version=$(clean_version); then
      note="no nuget.org version from nbgv's output; no nuget.org alpha"
    else
      version=$nuget_version
      rc=0
      note=$(nuget_due "$nuget_version" daily) || rc=$?
      case $rc in
        0) nuget_org=true skip=false ;;
        3) ;;
        *) echo "::warning::nuget.org lookup failed; no nuget.org alpha from this run (the next green CI run tries again)" >&2
           note="nuget.org lookup failed; the next green CI run tries again" ;;
      esac
    fi
    ;;
  schedule | workflow_dispatch)
    version=$(clean_version)
    nuget_version=$version
    if [[ $EVENT_NAME == workflow_dispatch && ${PUBLISH_NUGET_ORG:-false} != true ]]; then
      feed=none
      note="dry run"
    elif [[ $REF != refs/heads/main ]]; then
      echo "::error::nuget.org prereleases are published from main only (this run: $REF)" >&2
      exit 1
    else
      feed=nuget.org
      rule=daily
      [[ $EVENT_NAME == workflow_dispatch ]] && rule=version
      # Any lookup failure stops the run rather than guessing.
      rc=0
      note=$(nuget_due "$version" "$rule") || rc=$?
      case $rc in
        0) nuget_org=true ;;
        3) skip=true ;;
        *) echo "::error::nuget.org lookup failed" >&2; exit 1 ;;
      esac
    fi
    ;;
  *)
    echo "::error::unexpected event $EVENT_NAME" >&2
    exit 1
    ;;
esac

[[ -n $note ]] && echo "$note" >&2
emit "feed=$feed
version=$version
skip=$skip
nuget_org=$nuget_org
nuget_version=$nuget_version
note=$note"
