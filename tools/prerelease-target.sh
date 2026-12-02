#!/usr/bin/env bash
# Picks the feed and the package version of a prerelease.yml run (#1061, docs/releasing.md "Prerelease feed").
#
#   workflow_run (a green CI push run of main)  → GitHub Packages, nbgv's NuGetPackageVersion (0.6.323-alpha.g70c95c69fc)
#   schedule (daily) / workflow_dispatch with publish-nuget-org → nuget.org, 0.6.0-alpha.<height>
#   workflow_dispatch without it                → no feed (pack only: a dry run whose artifact holds the nuget.org packages)
#
# nuget.org versions are permanent and listed, so they get a clean ordered SemVer 2 prerelease: <major.minor>.0-<tag>.<height>
# sorts above every 0.5.x / 0.3.x and below 0.6.0 and every later 0.6.N release. nbgv's own form 0.6.<height>-alpha.g<commit>
# would sort above the release branch's 0.6.N for N < height, so it stays on GitHub Packages.
#
# Input (environment): EVENT_NAME, REF (github.ref), PUBLISH_NUGET_ORG (dispatch input, true/false), MAJOR_MINOR, HEIGHT,
# PRERELEASE (nbgv PrereleaseVersion, "-alpha"), NBGV_VERSION (nbgv NuGetPackageVersion), NUGET_INDEX (flat-container index of
# the Sharplight package; "none" skips the lookup). Output: feed=github|nuget.org|none, version=..., skip=true|false as
# key=value lines on stdout and, under GitHub Actions, in $GITHUB_OUTPUT.
set -euo pipefail

: "${EVENT_NAME:?}" "${MAJOR_MINOR:?}" "${HEIGHT:?}" "${NBGV_VERSION:?}"
REF=${REF:-refs/heads/main}
PRERELEASE=${PRERELEASE:-}
NUGET_INDEX=${NUGET_INDEX:-https://api.nuget.org/v3-flatcontainer/sharplight/index.json}

clean_version() {
  local tag=${PRERELEASE#-}
  if ! [[ $tag =~ ^[a-z]+$ ]]; then
    echo "::error::no plain prerelease tag such as -alpha in nbgv's version (PrereleaseVersion '$PRERELEASE'; main's version.json must have one, and release/* refs are public releases)" >&2
    exit 1
  fi
  if ! [[ $MAJOR_MINOR =~ ^[0-9]+\.[0-9]+$ && $HEIGHT =~ ^[0-9]+$ ]]; then
    echo "::error::unexpected nbgv output (MajorMinorVersion '$MAJOR_MINOR', VersionHeight '$HEIGHT')" >&2
    exit 1
  fi
  echo "$MAJOR_MINOR.0-$tag.$HEIGHT"
}

skip=false
case "$EVENT_NAME" in
  workflow_run)
    feed=github
    version=$NBGV_VERSION
    ;;
  schedule | workflow_dispatch)
    version=$(clean_version)
    if [[ $EVENT_NAME == workflow_dispatch && ${PUBLISH_NUGET_ORG:-false} != true ]]; then
      feed=none
    elif [[ $REF != refs/heads/main ]]; then
      echo "::error::nuget.org prereleases are published from main only (this run: $REF)" >&2
      exit 1
    else
      feed=nuget.org
      if [[ $NUGET_INDEX != none ]]; then
        # 404 = the package has no version yet; any other failure stops the run rather than guessing.
        status=$(curl -sS -o index.json -w '%{http_code}' "$NUGET_INDEX")
        if [[ $status == 200 ]]; then
          if python3 -c 'import json,sys; sys.exit(0 if sys.argv[1].lower() in json.load(open("index.json"))["versions"] else 1)' "$version"; then
            echo "$version is on nuget.org already (no main commit since the last publication)" >&2
            skip=true
          fi
        elif [[ $status != 404 ]]; then
          echo "::error::nuget.org index lookup failed (HTTP $status)" >&2
          exit 1
        fi
        rm -f index.json
      fi
    fi
    ;;
  *)
    echo "::error::unexpected event $EVENT_NAME" >&2
    exit 1
    ;;
esac

out="feed=$feed
version=$version
skip=$skip"
echo "$out"
if [[ -n ${GITHUB_OUTPUT:-} ]]; then echo "$out" >> "$GITHUB_OUTPUT"; fi
