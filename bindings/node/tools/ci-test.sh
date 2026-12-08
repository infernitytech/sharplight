#!/usr/bin/env bash
# bindings/node/tools/ci-test.sh PACKAGE OUT_DIR
#
# The npm packages of a C API package (packaging/c-api/package.sh output: the sharplight-c-VERSION-RID folder), tested (#2119):
#   1. npm ci in bindings/node (package-lock.json), npm run typecheck;
#   2. the platform package @sharplight/native-<os>-<cpu> into OUT_DIR (tools/build-packages.js: sharplight-native-<os>-<cpu>-<version>.tgz,
#      for the c-api-<rid> artifact and tools/publish.sh) and the main package sharplight of the same version into a temporary folder
#      (tools/publish.sh builds it again for publishing);
#   3. both installed into a new project as a user would (npm install of the two archives; the other platforms' optional dependencies
#      are not published for this version, so npm skips them): sharplight must load the library from the platform package;
#   4. the test suite with the platform package installed into bindings/node and SHARPLIGHT_LIBRARY unset, so the library comes from the
#      platform package (SHARPLIGHT_TEST_PLATFORM_PACKAGE=1 checks that); then under Bun and Deno when they are on PATH.
# Models: the SHARPLIGHT_TEST_* variables of test/library.test.js; tests whose model is missing skip. The layout test needs `cc`.
set -euo pipefail
# Windows runners (Git Bash): node / npm do not read MSYS paths (/tmp/..., /d/a/...), so paths go through cygpath -m there.
native() { if command -v cygpath > /dev/null; then cygpath -m "$1"; else printf '%s' "$1"; fi; }
package="$(native "$(cd "$1" && pwd)")"
mkdir -p "$2"
out="$(native "$(cd "$2" && pwd)")"
here="$(cd "$(dirname "$0")" && pwd)"
node_dir="$(cd "$here/.." && pwd)"
version="$(cut -d' ' -f1 "$package/VERSION")"

cd "$node_dir"
npm ci --no-audit --no-fund
npm run typecheck

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
platform_tgz="$(node tools/build-packages.js platform "$package" --out "$out")"
main_tgz="$(node tools/build-packages.js main --version "$version" --out "$(native "$scratch")")"
echo "npm packages: $platform_tgz $main_tgz"

# 3. As a user installs it.
user="$scratch/user"
mkdir "$user"
(
    cd "$user"
    echo '{ "name": "sharplight-install-check", "private": true, "type": "module" }' > package.json
    npm install --no-audit --no-fund "$platform_tgz" "$main_tgz"
    env -u SHARPLIGHT_LIBRARY node --input-type=module -e "
import path from 'node:path';
import { PLATFORM_PACKAGE, libraryPath, version } from 'sharplight';
const v = version();
const where = libraryPath();
const expected = path.join(process.cwd(), 'node_modules', PLATFORM_PACKAGE, 'lib') + path.sep;
console.log('installed sharplight:', v, 'from', where);
if (!where.startsWith(expected)) { console.error('expected the library from ' + expected); process.exit(1); }
"
)

# 4. The test suite against the platform package.
npm install --no-save --no-audit --no-fund "$platform_tgz"
export SHARPLIGHT_TEST_PLATFORM_PACKAGE=1
env -u SHARPLIGHT_LIBRARY npm test
if command -v bun > /dev/null; then
    env -u SHARPLIGHT_LIBRARY bun test
fi
if command -v deno > /dev/null; then
    env -u SHARPLIGHT_LIBRARY deno test --allow-all test/
    deno check test/types/usage.ts
fi
