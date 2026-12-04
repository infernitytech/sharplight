#!/usr/bin/env bash
# Prints the URL of another run of this workflow that uploaded the marker artifact <name> (nuget-org-pushed-<package id, lower
# case>: uploaded right after a successful nuget.org push of the daily alpha, #1386) in the last NUGET_MIN_AGE_HOURS (20), or
# nothing. nuget.org lists a pushed version only minutes later, so tools/prerelease-target.sh recheck takes this as "the day's alpha
# is out" (RECENT_PUBLICATION). One API call instead of a jobs lookup per run (prerelease.yml also runs for every C API / Packages
# run since #1386). Needs GH_TOKEN with actions: read, GITHUB_REPOSITORY and GITHUB_RUN_ID.
set -euo pipefail

name=${1:?usage: $0 <marker artifact name>}
hours=${NUGET_MIN_AGE_HOURS:-20}
since=$(date -u -d "-$hours hours" +%Y-%m-%dT%H:%M:%SZ)
gh api "repos/$GITHUB_REPOSITORY/actions/artifacts?name=$name&per_page=100" --jq \
  "[.artifacts[] | select(.created_at >= \"$since\" and .workflow_run.id != ${GITHUB_RUN_ID:-0})] | sort_by(.created_at) | last |
   if . == null then \"\" else \"$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/\(.workflow_run.id)\" end"
