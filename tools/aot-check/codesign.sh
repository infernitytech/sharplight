#!/usr/bin/env bash
# macOS: codesign.sh DIR [ENTITLEMENTS.plist] signs every Mach-O file in DIR ad hoc with the hardened runtime (`--options runtime`), as
# a Developer ID build would be signed before notarization, and checks that no entitlement allows JIT or unsigned executable memory
# (com.apple.security.cs.allow-jit / allow-unsigned-executable-memory): a NativeAOT app must run without them. tools/aot-check/publish.sh
# calls it when AOT_CODESIGN is set (docs/native-aot.md "macOS: hardened runtime").
set -euo pipefail
dir="$1"
entitlements="${2:-}"
# A failed publish left no folder: macos.yml's first run (46820010803) "signed 0 Mach-O file(s)" and went on (#687).
[[ -d "$dir" ]] || { echo "aot-check: $dir does not exist" >&2; exit 1; }
# Only the keys count: the plist's comment names the two entitlements it leaves out (#685).
if [[ -n "$entitlements" ]] && grep -qE '<key>[^<]*(allow-jit|allow-unsigned-executable-memory)' "$entitlements"; then
    echo "aot-check: $entitlements allows JIT or unsigned executable memory" >&2
    exit 1
fi
args=(--force --sign - --options runtime)
if [[ -n "$entitlements" ]]; then args+=(--entitlements "$entitlements"); fi
signed=0
# Libraries first, the executables last (inside out, as for an app bundle).
while IFS= read -r -d '' file; do
    if file -b "$file" | grep -q 'Mach-O'; then
        codesign "${args[@]}" "$file"
        echo "aot-check: signed ${file#"$dir"/}"
        signed=$((signed + 1))
    fi
done < <(find "$dir" -type f -not -path '*.dSYM/*' \( -name '*.dylib' -o -name '*.so' \) -print0; find "$dir" -type f -not -path '*.dSYM/*' -perm -u+x ! -name '*.dylib' ! -name '*.so' -print0)
echo "aot-check: signed $signed Mach-O file(s) in $dir with the hardened runtime"
[[ $signed -gt 0 ]] || { echo "aot-check: no Mach-O file in $dir" >&2; exit 1; }
while IFS= read -r -d '' file; do
    if file -b "$file" | grep -q 'Mach-O.*executable'; then
        codesign --verify --strict --verbose=1 "$file"
        codesign --display --verbose=1 "$file" 2>&1 | grep -E 'flags=.*runtime' > /dev/null || { echo "aot-check: $file has no hardened runtime flag" >&2; exit 1; }
        if codesign --display --entitlements - "$file" 2>/dev/null | grep -qE 'allow-jit|allow-unsigned-executable-memory'; then
            echo "aot-check: $file has a JIT entitlement" >&2
            exit 1
        fi
    fi
done < <(find "$dir" -type f -not -path '*.dSYM/*' -perm -u+x -print0)
