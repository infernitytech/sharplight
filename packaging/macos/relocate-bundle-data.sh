#!/usr/bin/env bash
# Moves every file of <bundle>.app/Contents/MacOS that is not Mach-O (managed .dll, .json, .md, assets, ...) to Contents/Resources/app
# (same relative path) and leaves a relative symlink in its place (#844).
#
# Why: codesign keeps the signature of a non-Mach-O file in Contents/MacOS in extended attributes (com.apple.cs.*). vpk writes the
# Velopack .nupkg (what the in-app updater applies) with System.IO.Compression, which drops xattrs, so a bundle installed or updated
# from it fails `codesign --verify --deep --strict` ("code object is not signed at all ... In subcomponent: Contents/MacOS/<x>.dll").
# Files in Contents/Resources are sealed by hash in _CodeSignature/CodeResources instead, and symlinks are sealed as symlinks; vpk
# stores symlinks in the .nupkg as "<name>.__symlink" entries that the updater turns back into symlinks (Velopack does the same for
# its own sq.version). The .NET apphost and the runtime load the managed assemblies through the symlinks and resolve them to
# Contents/Resources/app, so AppContext.BaseDirectory is Contents/Resources/app/ (hence the links back to the Mach-O files).
#
# Usage: relocate-bundle-data.sh <bundle.app>   (run it on the unsigned bundle of `vpk bundle`, before `vpk pack` signs it)
set -euo pipefail

app="${1:?app bundle required}"
macos="$app/Contents/MacOS"
data="$app/Contents/Resources/app"
[ -d "$macos" ] || { echo "$app has no Contents/MacOS" >&2; exit 1; }
if [ -e "$data" ]; then
    echo "$data exists already (relocated twice?)" >&2
    exit 1
fi

is_macho() {
    # Mach-O 64 (cffaedfe / feedfacf), 32 (cefaedfe / feedface) and universal (cafebabe) magics.
    case "$(head -c 4 "$1" | od -An -tx1 | tr -d ' \n')" in
        cffaedfe|feedfacf|cefaedfe|feedface|cafebabe) return 0 ;;
        *) return 1 ;;
    esac
}

# Relative path from the folder of <rel> (below Contents/<dir>/[app/]) back up to Contents.
up_to_contents() { # <rel> <depth of the base folder below Contents>
    local up="" dir i
    for ((i = 0; i < $2; i++)); do up="../$up"; done
    dir="$(dirname "$1")"
    while [ "$dir" != "." ]; do
        up="../$up"
        dir="$(dirname "$dir")"
    done
    printf '%s' "$up"
}

moved=0
kept=0
while IFS= read -r -d '' file; do
    rel="${file#"$macos"/}"
    mkdir -p "$data/$(dirname "$rel")"
    if is_macho "$file"; then
        # Mach-O stays in Contents/MacOS (signed in place); Contents/Resources/app links to it.
        ln -s "$(up_to_contents "$rel" 2)MacOS/$rel" "$data/$rel"
        kept=$((kept + 1))
    else
        mv "$file" "$data/$rel"
        ln -s "$(up_to_contents "$rel" 1)Resources/app/$rel" "$file"
        moved=$((moved + 1))
    fi
done < <(find "$macos" -type f -print0)

echo "relocate-bundle-data: $moved non-Mach-O files moved to Contents/Resources/app (symlinked from Contents/MacOS), $kept Mach-O files kept in Contents/MacOS (symlinked from Contents/Resources/app)"
