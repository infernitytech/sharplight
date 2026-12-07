#!/usr/bin/env bash
# bindings/node/tools/publish.sh [--dry-run] VERSION DIR
#
# Publishes the npm packages of VERSION (#2119, docs/node.md "Packages"): the five platform packages
# DIR/sharplight-native-<os>-<cpu>-VERSION.tgz (tools/ci-test.sh of each runtime's build job), then sharplight itself, built here with
# them as optionalDependencies (tools/build-packages.js main), so its optional dependencies exist when it appears. A package that npm
# has at this version already is skipped (re-runs of a release push publish what is missing). Prerelease versions (with "-") get the
# dist-tag next, so `npm install sharplight` keeps installing the newest stable version; stable versions get latest.
#
# Authentication: NODE_AUTH_TOKEN (the repository secret NPM_TOKEN, a granular token that may publish sharplight and @sharplight/*)
# when set, else npm's trusted publishing (OIDC: GitHub Actions with id-token: write, npm 11.5.1 or later, a trusted publisher for
# c-api.yml on each package). In GitHub Actions the packages carry provenance. --dry-run checks and packs everything, publishes nothing.
set -euo pipefail
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi
version="$1"
dir="$(cd "$2" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"
platforms=(linux-x64 linux-arm64 darwin-arm64 win32-x64 win32-arm64)

tag=latest
if [[ "$version" == *-* ]]; then tag=next; fi

archives=()
for platform in "${platforms[@]}"; do
    archive="$dir/sharplight-native-$platform-$version.tgz"
    if [[ ! -f "$archive" ]]; then
        echo "publish: $archive is missing (every runtime's build job must have built its platform package)" >&2
        exit 1
    fi
    archives+=("$archive")
done
main_dir="$(mktemp -d)"
trap 'rm -rf "$main_dir"' EXIT
archives+=("$(node "$here/build-packages.js" main --version "$version" --out "$main_dir")")

if [[ -n "${NODE_AUTH_TOKEN:-}" ]]; then
    printf '//registry.npmjs.org/:_authToken=${NODE_AUTH_TOKEN}\n' > "$main_dir/.npmrc"
    export npm_config_userconfig="$main_dir/.npmrc"
    echo "publish: authenticating with NODE_AUTH_TOKEN"
else
    echo "publish: no NODE_AUTH_TOKEN, using npm trusted publishing (OIDC; npm $(npm --version))"
fi
flags=(--access public --tag "$tag")
if $dry_run; then
    flags+=(--dry-run)
elif [[ "${GITHUB_ACTIONS:-}" == true ]]; then
    flags+=(--provenance)
fi

for archive in "${archives[@]}"; do
    name="$(tar -xzOf "$archive" package/package.json | node -e 'let s = ""; process.stdin.on("data", (d) => (s += d)).on("end", () => console.log(JSON.parse(s).name))')"
    if npm view "$name@$version" version > /dev/null 2>&1; then
        echo "publish: $name@$version is on npm already, skipped"
        continue
    fi
    echo "publish: $name@$version (dist-tag $tag)$($dry_run && echo ', dry run')"
    npm publish "$archive" "${flags[@]}"
done
