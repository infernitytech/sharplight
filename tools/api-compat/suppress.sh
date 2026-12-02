#!/usr/bin/env bash
# Regenerates api/suppressions/<PackageId>.xml: the API breaks of every package against the baseline version in
# api/ApiCompat.props (the last version on nuget.org). Run it after an intended break, then describe the break in
# docs/migration.md (tools/api-compat/check.py fails until every suppressed type is named there). See docs/releasing.md
# "API compatibility".
#   tools/api-compat/suppress.sh            # build + pack in Release, rewrite the suppression files
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
cd "$root"
# A suppression file only lists what is still broken: drop the old ones first, so fixed breaks disappear.
rm -f api/suppressions/*.xml
dotnet pack Sharplight.slnx -c Release -o "$out" -p:ApiCompatGenerateSuppressionFile=true -v:q -nologo
python3 tools/api-compat/check.py
