#!/usr/bin/env bash
# Checks that Sharplight Studio's PDFium library (bblanchon.PDFium.<OS>, picked by StudioPdfium in Sharplight.Studio.csproj; #534, #720)
# sits next to the executable and loads, in the publish output and in every package pack-studio.sh made from it:
#
#   publish output       <lib> next to sharplight-studio[.exe]; `sharplight-studio --pdf-check` renders page 1 of a generated PDF
#   full .nupkg          (what Setup.exe, the .pkg and the in-app updater install) <lib> in the executable's folder
#   Linux                the AppImage (in the .nupkg on Linux): extracted, <lib> in usr/bin, --pdf-check run through the AppImage itself
#                        (APPIMAGE_EXTRACT_AND_RUN, no FUSE needed); the tar.gz lists <lib> at its root
#   Windows              the portable zip: current/pdfium.dll, --pdf-check from there
#   macOS                the portable zip's .app: Contents/MacOS/libpdfium.dylib, --pdf-check from inside the bundle as shipped; its seal must pass
#                        `codesign --verify --deep --strict` (#838), `spctl -a -vv` is a notice; the .pkg's payload carries the library and verifies too;
#                        the full .nupkg's lib/app, extracted as Velopack's updater does (no xattrs, "<name>.__symlink" entries back to symlinks),
#                        must verify too and run --pdf-check (#844), and Contents/MacOS of the bundle may hold only Mach-O files and symlinks
#
# Usage: packaging/smoke/studio-pdfium-check.sh <rid> <publish dir> <velopack output dir> <version>
# Run it on a runner of the RID's OS and architecture (studio.yml's package job, after pack-studio.sh with STUDIO_WORK set).
set -euo pipefail

rid="${1:?runtime identifier required}"
publish="${2:?publish directory required}"
out="${3:?velopack output directory required}"
version="${4:?version required}"

# Absolute paths: the AppImage step runs from a scratch directory, and studio.yml passes the output directory relative to the checkout
# (#782: `artifacts/studio/...AppImage` was not found from there, exit 127 without an annotation).
absolute() {
    if [ -d "$1" ]; then (cd "$1" && pwd); else echo "$1"; fi
}
publish="$(absolute "$publish")"
out="$(absolute "$out")"

case "$rid" in
    win-*) lib=pdfium.dll; exe=sharplight-studio.exe ;;
    osx-*) lib=libpdfium.dylib; exe=sharplight-studio ;;
    linux-*) lib=libpdfium.so; exe=sharplight-studio ;;
    *) echo "Unsupported runtime identifier: $rid" >&2; exit 2 ;;
esac

py="$(command -v python3 || command -v python)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
failed=0

# A command that ends the script (set -e) gets an annotation of its own; check-run annotations are what the public mirror shows without a token.
trap 'status=$?; echo "::error title=PDFium ($rid)::line $LINENO: \`$BASH_COMMAND\` exited with $status"' ERR

fail() {
    echo "::error title=PDFium ($rid)::$*"
    failed=1
}

# Runs `<exe> --pdf-check`; its line is the result, also as a notice (readable from the public mirror's annotations, #782).
run_check() {
    local what="$1"
    shift
    local line
    if line="$("$@" --pdf-check 2>&1)"; then
        echo "$what: $line"
        echo "::notice title=PDFium ($rid)::$what: $line"
    else
        fail "$what: --pdf-check failed: $line"
    fi
}

# macOS: `codesign --verify --deep --strict` of a bundle must pass (an error otherwise); the signature kind and Gatekeeper's
# `spctl -a -vv` verdict are notices ("rejected" is expected for an ad-hoc seal, which Gatekeeper lets users approve with Open Anyway).
verify_bundle() {
    local what="$1" bundle="$2" verify kind assess
    if verify="$(codesign --verify --deep --strict "$bundle" 2>&1)"; then
        kind="$(codesign -dv "$bundle" 2>&1 | grep -E '^(Signature|TeamIdentifier|Sealed Resources)' | tr '\n' ' ')"
        echo "$what: codesign --verify --deep --strict passed ($kind)"
        echo "::notice title=PDFium ($rid)::$what: codesign --verify --deep --strict passed ($kind)"
    else
        fail "$what: codesign --verify --deep --strict of $(basename "$bundle") failed: $verify"
    fi
    assess="$(spctl -a -vv -t exec "$bundle" 2>&1 | tr '\n' ' ' || true)"
    assess="${assess//"$bundle"/$(basename "$bundle")}"
    echo "$what: spctl: $assess"
    echo "::notice title=PDFium ($rid)::$what: spctl -a -vv: $assess"
}

# macOS (#844): Contents/MacOS may hold only Mach-O files and symlinks. codesign keeps the signature of any other file there in xattrs,
# which the .nupkg drops (pack-studio.sh moves such files to Contents/Resources/app with packaging/macos/relocate-bundle-data.sh).
check_macos_dir() {
    local what="$1" bundle="$2" file magic others=""
    while IFS= read -r -d '' file; do
        magic="$(head -c 4 "$file" | od -An -tx1 | tr -d ' \n')"
        case "$magic" in
            cffaedfe|feedfacf|cefaedfe|feedface|cafebabe) ;;
            *) others="$others ${file#"$bundle/Contents/MacOS/"}" ;;
        esac
    done < <(find "$bundle/Contents/MacOS" -type f -print0)
    if [ -n "$others" ]; then
        fail "$what: Contents/MacOS holds files that are not Mach-O (their signatures live in xattrs the .nupkg drops):$(echo "$others" | cut -c1-600)"
    else
        echo "$what: Contents/MacOS holds only Mach-O files and symlinks"
    fi
}

# macOS: extracts the lib/app bundle of a full .nupkg the way Velopack's updater does (src/lib-rust/src/bundle.rs): plain zip entries
# without extended attributes, "<name>.__symlink" entries (the link target as text) become symlinks, every file mode 755.
extract_nupkg_app() {
    "$py" - "$1" "$2" <<'PY'
import os, sys, zipfile
archive, dest = sys.argv[1:3]
prefix = "lib/app/"
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        if not info.filename.startswith(prefix) or info.is_dir():
            continue
        path = os.path.join(dest, info.filename[len(prefix):])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = z.read(info)
        if path.endswith(".__symlink"):
            os.symlink(data.decode("utf-8"), path[: -len(".__symlink")])
        else:
            with open(path, "wb") as f:
                f.write(data)
            os.chmod(path, 0o755)
PY
}

# Whether a zip archive has <lib> in the folder of the entry named <exe> (prints both entries).
zip_has_lib_next_to_exe() {
    "$py" - "$1" "$exe" "$lib" <<'PY'
import posixpath, sys, zipfile
archive, exe, lib = sys.argv[1:4]
names = zipfile.ZipFile(archive).namelist()
exes = [n for n in names if posixpath.basename(n) == exe and "/Update" not in n]
if not exes:
    print(f"{exe} not found")
    sys.exit(1)
folder = posixpath.dirname(exes[0])
want = posixpath.join(folder, lib) if folder else lib
print(f"{exes[0]}, {want}")
sys.exit(0 if want in names else 1)
PY
}

# Publish output.
if [ -f "$publish/$lib" ]; then
    echo "publish: $lib present ($(wc -c < "$publish/$lib") bytes)"
    run_check publish "$publish/$exe"
else
    fail "publish: $lib is missing from $publish"
fi

# The full package of this version (the output directory may also hold the previous release's, fetched for deltas).
full=("$out"/*"-$version-"*full.nupkg)
if [ ! -f "${full[0]}" ]; then
    fail "no *-$version-*full.nupkg in $out"
elif [[ "$rid" == linux-* ]]; then
    # On Linux the package holds the AppImage, checked below.
    if "$py" -c "import sys, zipfile; sys.exit(0 if any(n.endswith('.AppImage') for n in zipfile.ZipFile(sys.argv[1]).namelist()) else 1)" "${full[0]}"; then
        echo "nupkg: carries the AppImage"
    else
        fail "nupkg: $(basename "${full[0]}") carries no AppImage"
    fi
elif where="$(zip_has_lib_next_to_exe "${full[0]}")"; then
    echo "nupkg: $where"
else
    fail "nupkg: $(basename "${full[0]}"): $lib is not next to $exe ($where)"
fi

case "$rid" in
    linux-*)
        appimage=("$out"/*.AppImage)
        if [ ! -f "${appimage[0]}" ]; then
            fail "no AppImage in $out"
        else
            chmod +x "${appimage[0]}"
            (cd "$scratch" && "${appimage[0]}" --appimage-extract >/dev/null)
            bin="$(dirname "$(find "$scratch/squashfs-root" -type f -name "$exe" | head -n 1)")"
            if [ -f "$bin/$lib" ]; then
                echo "AppImage: $lib next to $exe in ${bin#"$scratch/squashfs-root/"}"
            else
                fail "AppImage: $lib is not next to $exe"
            fi
            # The AppImage as users start it (extract-and-run instead of FUSE, which the runners lack).
            run_check AppImage env APPIMAGE_EXTRACT_AND_RUN=1 "${appimage[0]}"
        fi
        archive="$out/sharplight-studio-$version-$rid.tar.gz"
        # (the listing first: grep -q would end the pipe early, and pipefail turns tar's SIGPIPE into a failure)
        listing="$(tar -tzf "$archive" || true)"
        if grep -qx "\./$lib" <<< "$listing"; then
            echo "tar.gz: $lib at the root"
        else
            fail "tar.gz: $lib is missing from $(basename "$archive")"
        fi
        ;;
    win-*)
        portable=("$out"/*Portable.zip)
        if [ ! -f "${portable[0]}" ]; then
            fail "no portable zip in $out"
        elif where="$(zip_has_lib_next_to_exe "${portable[0]}")"; then
            echo "portable zip: $where"
            "$py" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "${portable[0]}" "$scratch/portable"
            run_check "portable zip" "$scratch/portable/current/$exe"
        else
            fail "portable zip: $lib is not next to $exe ($where)"
        fi
        ;;
    osx-*)
        portable=("$out"/*Portable.zip)
        if [ ! -f "${portable[0]}" ]; then
            fail "no portable zip in $out"
        else
            # ditto keeps the bundle's signature, symlinks and modes intact.
            ditto -x -k "${portable[0]}" "$scratch/portable"
            app="$(find "$scratch/portable" -maxdepth 2 -name '*.app' -type d | head -n 1)"
            if [ -z "$app" ]; then
                fail "portable zip: no .app bundle"
            elif [ ! -f "$app/Contents/MacOS/$lib" ]; then
                fail "portable zip: $lib is not in $(basename "$app")/Contents/MacOS"
            else
                echo "app: $(basename "$app")/Contents/MacOS/$lib"
                # The bundle as shipped must carry a valid seal (#838: pack-studio.sh seals it ad hoc without a Developer ID identity);
                # a quarantined copy whose signature does not verify is "damaged" to Gatekeeper, with no way to open it.
                verify_bundle app "$app"
                check_macos_dir app "$app"
                echo "app: $lib $(codesign -dv "$app/Contents/MacOS/$lib" 2>&1 | grep -E '^(Signature|CodeDirectory)' | tr '\n' ' ')"
                run_check app "$app/Contents/MacOS/$exe"
            fi
        fi
        # The full package: what the in-app updater (and an install from the package) puts on disk (#844).
        if [ -f "${full[0]}" ]; then
            nupkg_app="$scratch/nupkg/sharplight-studio.app"
            extract_nupkg_app "${full[0]}" "$nupkg_app"
            verify_bundle nupkg "$nupkg_app"
            check_macos_dir nupkg "$nupkg_app"
            run_check nupkg "$nupkg_app/Contents/MacOS/$exe"
        fi
        pkg=("$out"/*.pkg)
        if [ -f "${pkg[0]}" ]; then
            pkgutil --expand-full "${pkg[0]}" "$scratch/pkg" >/dev/null
            if [ -n "$(find "$scratch/pkg" -path "*.app/Contents/MacOS/$lib" -print -quit)" ]; then
                echo "pkg: $lib in the bundle's Contents/MacOS"
            else
                fail "pkg: $lib is missing from $(basename "${pkg[0]}")"
            fi
            pkg_app="$(find "$scratch/pkg" -name '*.app' -type d -prune | head -n 1)"
            if [ -n "$pkg_app" ]; then
                verify_bundle pkg "$pkg_app"
            else
                fail "pkg: no .app bundle in the payload of $(basename "${pkg[0]}")"
            fi
        else
            fail "no .pkg in $out"
        fi
        ;;
esac

if [ "$failed" -ne 0 ]; then
    exit 1
fi
echo "PDFium checks of $rid passed"
