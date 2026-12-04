#!/usr/bin/env bash
# nuget.org pushes go through one workflow file (#1386). nuget.org's trusted publishing policy of the account names a single
# workflow file, prerelease.yml (environment nuget), so a NuGet/login from any other workflow is refused ("Workflow mismatch for
# policy 'sharplight'"). The workflows that build packages for nuget.org (c-api.yml: the daily Sharplight.Native alpha and its
# release/* publication; packages.yml: the release/* libraries) therefore only stage them as artifact `nuget-org-push`, and
# prerelease.yml's job nuget-org-relay (workflow_run of "C API" / "Packages") checks and pushes them (docs/releasing.md,
# "nuget.org publishing").
#
# Usage:
#   tools/nuget-org-push.sh stage <rule> <package-id> <version> <warn|error> <nupkg>...
#       (source workflow) copies the packages into ./nuget-org-push with a manifest push.env (rule, package, version). Packages above
#       nuget.org's 250 MB limit are left out with a warning (warn: Sharplight.Cuda.Blas among the libraries) or fail (error).
#       rule: daily (the daily alpha), version (a manual alpha: whenever the version is new), release (a release/* publication).
#   tools/nuget-org-push.sh check <dir> <head-branch>
#       (prerelease.yml) validates the downloaded manifest against the triggering run's branch (alphas from main only, releases
#       from release/* only) and the package files, and writes rule / package / version / index (the package's nuget.org
#       flat-container index) / marker (the artifact name of tools/nuget-org-recent.sh) as key=value lines to stdout and
#       $GITHUB_OUTPUT.
#   tools/nuget-org-push.sh push <dir>
#       (prerelease.yml, after NuGet/login) pushes every package of <dir> with NUGET_API_KEY (--skip-duplicate).
set -euo pipefail

LIMIT=$((250 * 1024 * 1024))
SOURCE=${NUGET_SOURCE:-https://api.nuget.org/v3/index.json}

die() { echo "::error::$*" >&2; exit 1; }
emit() {
  echo "$1"
  if [[ -n ${GITHUB_OUTPUT:-} ]]; then echo "$1" >> "$GITHUB_OUTPUT"; fi
}

valid_package() { [[ $1 =~ ^Sharplight(\.[A-Za-z0-9]+)*$ ]]; }
# The daily / manual alpha: <major>.<minor>.0-<tag>.<height> (tools/prerelease-target.sh). A release: nbgv's public version.
valid_alpha() { [[ $1 =~ ^[0-9]+\.[0-9]+\.0-[a-z]+\.[0-9]+$ ]]; }
valid_release() { [[ $1 =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; }

check_versions() {
  local rule=$1 version=$2
  case $rule in
    daily | version) valid_alpha "$version" || die "alpha version '$version' is not <major>.<minor>.0-<tag>.<height>" ;;
    release) valid_release "$version" || die "release version '$version' is not a SemVer version" ;;
    *) die "unknown rule '$rule' (daily, version or release)" ;;
  esac
}

case ${1:-} in
  stage)
    (($# >= 6)) || die "usage: $0 stage <rule> <package-id> <version> <warn|error> <nupkg>..."
    rule=$2 package=$3 version=$4 oversize=$5
    shift 5
    check_versions "$rule" "$version"
    valid_package "$package" || die "unexpected package id '$package'"
    [[ $oversize == warn || $oversize == error ]] || die "oversize must be warn or error, not '$oversize'"
    rm -rf nuget-org-push
    mkdir nuget-org-push
    count=0
    for package_file in "$@"; do
      [[ -f $package_file ]] || die "no package $package_file"
      name=$(basename "$package_file")
      [[ $name == Sharplight.* && $name == *".$version.nupkg" ]] || die "$name is not a Sharplight package of version $version"
      if [[ $(stat -c %s "$package_file") -gt $LIMIT ]]; then
        if [[ $oversize == error ]]; then die "$name exceeds nuget.org's 250 MB limit ($(du -h "$package_file" | cut -f1))"; fi
        echo "::warning::$name exceeds nuget.org's 250 MB limit; not pushed"
        continue
      fi
      cp "$package_file" nuget-org-push/
      # The symbol package next to it, which `dotnet nuget push` pushes along (Directory.Build.props: snupkg).
      if [[ -f ${package_file%.nupkg}.snupkg ]]; then cp "${package_file%.nupkg}.snupkg" nuget-org-push/; fi
      count=$((count + 1))
    done
    ((count > 0)) || die "no package to push"
    printf 'rule=%s\npackage=%s\nversion=%s\n' "$rule" "$package" "$version" > nuget-org-push/push.env
    echo "Staged $count package(s) of $package $version for nuget.org (rule $rule)"
    ;;

  check)
    (($# == 3)) || die "usage: $0 check <dir> <head-branch>"
    dir=$2 branch=$3
    [[ -f $dir/push.env ]] || die "$dir/push.env is missing"
    rule= package= version=
    while IFS='=' read -r key value; do
      case $key in
        rule) rule=$value ;;
        package) package=$value ;;
        version) version=$value ;;
        '') ;;
        *) die "unexpected key '$key' in push.env" ;;
      esac
    done < "$dir/push.env"
    check_versions "$rule" "$version"
    valid_package "$package" || die "unexpected package id '$package'"
    case $rule in
      daily | version) [[ $branch == main ]] || die "alphas are published from main only (this run: $branch)" ;;
      release) [[ $branch == release/* ]] || die "releases are published from release/* only (this run: $branch)" ;;
    esac
    shopt -s nullglob
    files=("$dir"/*.nupkg)
    ((${#files[@]} > 0)) || die "no package in $dir"
    for package_file in "${files[@]}"; do
      name=$(basename "$package_file")
      # Every package of the hand-over carries the manifest's version (an alpha's Sharplight.Native.KernelCompiler.Android too).
      [[ $name == Sharplight.* && $name == *".$version.nupkg" ]] || die "$name is not a Sharplight package of version $version"
      [[ $(stat -c %s "$package_file") -le $LIMIT ]] || die "$name exceeds nuget.org's 250 MB limit"
    done
    for symbols in "$dir"/*.snupkg; do
      [[ -f ${symbols%.snupkg}.nupkg ]] || die "$(basename "$symbols") has no package next to it"
    done
    emit "rule=$rule"
    emit "package=$package"
    emit "version=$version"
    emit "index=https://api.nuget.org/v3-flatcontainer/${package,,}/index.json"
    # The marker artifact a successful alpha push uploads (tools/nuget-org-recent.sh reads it).
    emit "marker=nuget-org-pushed-${package,,}"
    ;;

  push)
    (($# == 2)) || die "usage: $0 push <dir>"
    : "${NUGET_API_KEY:?}"
    shopt -s nullglob
    files=("$2"/*.nupkg)
    ((${#files[@]} > 0)) || die "no package in $2"
    for package_file in "${files[@]}"; do
      dotnet nuget push "$package_file" --api-key "$NUGET_API_KEY" --source "$SOURCE" --skip-duplicate
    done
    ;;

  *)
    die "usage: $0 stage|check|push ..."
    ;;
esac
