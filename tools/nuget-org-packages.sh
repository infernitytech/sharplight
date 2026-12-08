#!/usr/bin/env bash
# The complete set of packages a Sharplight version publishes on nuget.org (#1395), so a release (or a daily alpha) cannot
# silently miss one. All of them are pushed by prerelease.yml (#1386, docs/releasing.md "nuget.org publishing").
#
#   libraries  every src/<Id>/<Id>.csproj that is packable (Directory.Build.props: everything under src/), except
#              Sharplight.Native (packed by c-api.yml, not by `dotnet pack Sharplight.slnx`) and Sharplight.Cuda.Blas (cuBLASLt,
#              ~375 MB: above nuget.org's 250 MB limit, for other feeds only; docs/cuda.md)
#   native     Sharplight.Native and Sharplight.Native.KernelCompiler.Android (c-api.yml, packaging/c-api/pack-nuget.sh)
#
# Usage:
#   tools/nuget-org-packages.sh list [libraries|native|all]
#       prints the package ids (default: all), one per line.
#   tools/nuget-org-packages.sh check-staged <dir> <version> [libraries|native]
#       (packages.yml / c-api.yml, after `tools/nuget-org-push.sh stage`) fails when a package of the set has no
#       <Id>.<version>.nupkg in <dir>, and warns about staged packages outside the set.
#   tools/nuget-org-packages.sh verify <version> [libraries|native|all]
#       (after a release or an alpha, by hand) asks nuget.org's flat-container index for every package of the set and lists the
#       ones that do not have <version> (nuget.org indexes a push a few minutes later). Exit 1 when one is missing.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FLAT=${NUGET_FLAT_CONTAINER:-https://api.nuget.org/v3-flatcontainer}
# Packable under src/ but never on nuget.org: the C API package (its own pack in c-api.yml) and the oversize cuBLASLt package.
EXCLUDED_LIBRARIES=(Sharplight.Native Sharplight.Cuda.Blas)
NATIVE=(Sharplight.Native Sharplight.Native.KernelCompiler.Android)

die() { echo "::error::$*" >&2; exit 1; }

libraries() {
  local project id excluded projects
  # nullglob: without src/ (a sparse checkout of tools/ only, #2250) the pattern must not stay literal and become the id '*'.
  shopt -s nullglob
  projects=("$ROOT"/src/*/*.csproj)
  shopt -u nullglob
  ((${#projects[@]} > 0)) || die "no libraries found: no src/*/*.csproj under $ROOT (a sparse checkout needs /src/*/*.csproj next to /tools/)"
  for project in "${projects[@]}"; do
    id=$(basename "$project" .csproj)
    [[ $(basename "$(dirname "$project")") == "$id" ]] || continue
    for excluded in "${EXCLUDED_LIBRARIES[@]}"; do
      [[ $id == "$excluded" ]] && continue 2
    done
    # An unconditional <IsPackable>false</IsPackable> takes the project out (a conditional one is a per-host choice).
    if grep -E '^\s*<IsPackable>\s*false\s*</IsPackable>' "$project" > /dev/null; then continue; fi
    echo "$id"
  done
}

packages() {
  case ${1:-all} in
    libraries) libraries ;;
    native) printf '%s\n' "${NATIVE[@]}" ;;
    all) libraries; printf '%s\n' "${NATIVE[@]}" ;;
    *) die "unknown set '$1' (libraries, native or all)" ;;
  esac
}

case ${1:-} in
  list)
    (($# <= 2)) || die "usage: $0 list [libraries|native|all]"
    packages "${2:-all}"
    ;;

  check-staged)
    (($# == 3 || $# == 4)) || die "usage: $0 check-staged <dir> <version> [libraries|native]"
    dir=$2 version=$3 set=${4:-libraries}
    [[ $set != all ]] || die "check-staged takes one set (libraries or native): each workflow stages its own"
    [[ -d $dir ]] || die "no directory $dir"
    ids=$(packages "$set") || exit 1
    mapfile -t expected <<< "$ids"
    [[ -n $ids ]] || die "no package in set $set"
    missing=()
    for id in "${expected[@]}"; do
      [[ -f $dir/$id.$version.nupkg ]] || missing+=("$id")
    done
    shopt -s nullglob
    for file in "$dir"/*.nupkg; do
      id=$(basename "$file" ".$version.nupkg")
      # Left out on purpose (above; prerelease.yml's push skips Sharplight.Cuda.Blas by size).
      printf '%s\n' "${EXCLUDED_LIBRARIES[@]}" | grep -Fx -- "$id" > /dev/null && continue
      printf '%s\n' "${expected[@]}" | grep -Fx -- "$id" > /dev/null || echo "::warning::$(basename "$file") is not in the nuget.org set '$set' (tools/nuget-org-packages.sh)"
    done
    if ((${#missing[@]} > 0)); then
      die "not staged for nuget.org ($version): ${missing[*]} — every package of set '$set' must be published (tools/nuget-org-packages.sh)"
    fi
    echo "All ${#expected[@]} packages of set '$set' staged for nuget.org ($version)"
    ;;

  verify)
    (($# == 2 || $# == 3)) || die "usage: $0 verify <version> [libraries|native|all]"
    version=$2
    # Not mapfile < <(...): a die in the process substitution would not stop the script.
    ids=$(packages "${3:-all}") || exit 1
    mapfile -t expected <<< "$ids"
    missing=()
    for id in "${expected[@]}"; do
      lower=${id,,}
      # 404 (an id nuget.org has never seen) gives an empty list.
      versions=$(curl -fsS "$FLAT/$lower/index.json" 2> /dev/null | tr -d ' \n' || true)
      if [[ $versions == *"\"${version,,}\""* ]]; then
        echo "ok       $id $version"
      else
        echo "missing  $id $version"
        missing+=("$id")
      fi
    done
    if ((${#missing[@]} > 0)); then
      echo "${#missing[@]} of ${#expected[@]} packages lack $version on nuget.org: ${missing[*]}" >&2
      exit 1
    fi
    echo "All ${#expected[@]} packages have $version on nuget.org"
    ;;

  *)
    die "usage: $0 list|check-staged|verify ..."
    ;;
esac
