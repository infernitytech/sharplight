#!/usr/bin/env bash
# bindings/rust/tools/publish.sh [--dry-run] VERSION
#
# Publishes the Rust crates of VERSION to crates.io (#2106, docs/rust.md "Releases"): sets the workspace version
# (bindings/rust/Cargo.toml [workspace.package] version, and sharplight's exact dependency `sharplight-sys = "=VERSION"` with it) in the
# checkout, then `cargo publish -p sharplight-sys`, then `-p sharplight`. VERSION is Nerdbank.GitVersioning's NuGetPackageVersion
# (SemVer 2, as the NuGet / npm packages and the Python wheel). A crate that crates.io has at this version already is skipped (re-runs of
# a release push publish what is missing).
#
# Authentication: CARGO_REGISTRY_TOKEN (the repository secret of the same name, a crates.io API token with the publish-new /
# publish-update scopes for sharplight and sharplight-sys). --dry-run sets the version and runs `cargo package --workspace` (packs both
# crates and builds them from the packed sources, sharplight against the packed sharplight-sys); it publishes nothing and needs no token.
# The version change stays in the working tree (CI checkouts are throwaway; locally `git checkout bindings/rust` undoes it).
set -euo pipefail
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi
version="${1:?usage: publish.sh [--dry-run] VERSION}"
root="$(cd "$(dirname "$0")/.." && pwd)"
workspace="$root/Cargo.toml"
crate="$root/sharplight/Cargo.toml"

# SemVer 2 without build metadata (crates.io ignores it, so two builds would collide).
if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
    echo "publish: '$version' is not a SemVer version without build metadata" >&2
    exit 1
fi

# The checked-in files must agree with each other before they are rewritten: sharplight depends on exactly the workspace's version.
current="$(sed -nE 's/^version = "([^"]+)"$/\1/p' "$workspace")"
if [[ -z "$current" ]] || ! grep -c "^sharplight-sys = { path = \"../sharplight-sys\", version = \"=$current\" }\$" "$crate" > /dev/null; then
    echo "publish: sharplight/Cargo.toml must depend on sharplight-sys = \"=$current\" (the workspace version of Cargo.toml)" >&2
    exit 1
fi
if [[ "$current" != "$version" ]]; then
    sed -i.bak -E "s/^version = \"$current\"\$/version = \"$version\"/" "$workspace"
    sed -i.bak -E "s/^(sharplight-sys = \\{ path = \"..\\/sharplight-sys\", version = \")=$current(\" \\})\$/\\1=$version\\2/" "$crate"
    rm -f "$workspace.bak" "$crate.bak"
    (cd "$root" && cargo update --workspace --quiet)
fi
echo "publish: sharplight-sys and sharplight $version$($dry_run && echo ', dry run')"

if $dry_run; then
    (cd "$root" && cargo package --workspace --allow-dirty)
    exit 0
fi

if [[ -z "${CARGO_REGISTRY_TOKEN:-}" ]]; then
    echo "publish: CARGO_REGISTRY_TOKEN is not set" >&2
    exit 1
fi
for name in sharplight-sys sharplight; do
    # crates.io's API wants a User-Agent; 200 = this version exists.
    status="$(curl -s -o /dev/null -w '%{http_code}' -A 'sharplight-release (github actions)' "https://crates.io/api/v1/crates/$name/$version")"
    if [[ "$status" == 200 ]]; then
        echo "publish: $name $version is on crates.io already, skipped"
        continue
    fi
    echo "publish: $name $version"
    # --allow-dirty: the version rewrite above. cargo publish waits until the new version is in the index, so sharplight resolves it.
    (cd "$root" && cargo publish -p "$name" --allow-dirty)
done
