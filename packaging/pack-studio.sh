#!/usr/bin/env bash
# Publishes Sharplight Studio self-contained for one runtime and packs it with Velopack (vpk) for one update channel.
#
# Usage: packaging/pack-studio.sh <rid> <channel> <version> <output dir> [release notes file]
#   rid      win-x64, win-arm64, linux-x64, linux-arm64 or osx-arm64 (run it on a runner of that OS and architecture)
#   channel  <rid>-stable or <rid>-unstable; installed apps only look for updates in the channel they were packed for
#   version  SemVer 2 (NuGetPackageVersion of Nerdbank.GitVersioning)
#   output   Velopack release directory. Fill it with `vpk download s3` first to get delta packages against the previous release.
#
# Environment (all optional):
#   VPK                      the vpk command (default: vpk)
#   STUDIO_UPDATE_URL        update feed URL baked into the app (see docs/studio.md, "Installing and updating")
#   STUDIO_WORK              scratch directory for the publish output (default: a temporary directory, removed at the end)
#   VPK_SIGN_TEMPLATE        Windows code signing command template for vpk (Authenticode), unused until a certificate exists
#   MACOS_SIGN_APP_IDENTITY  Developer ID Application identity for the .app; unset = ad-hoc seal ("-", #838), "none" = no codesign run
#   MACOS_SIGN_INSTALL_IDENTITY, MACOS_NOTARY_PROFILE
#                            Developer ID Installer identity and notarytool keychain profile, unused until the certificates exist
set -euo pipefail

rid="${1:?runtime identifier required}"
channel="${2:?channel required}"
version="${3:?version required}"
out="$(mkdir -p "${4:?output directory required}" && cd "$4" && pwd)"
notes="${5:-}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
vpk="${VPK:-vpk}"

work="${STUDIO_WORK:-}"
if [ -z "$work" ]; then
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
fi
mkdir -p "$work"
publish="$work/publish"
rm -rf "$publish"

props=()
if [ -n "${STUDIO_UPDATE_URL:-}" ]; then
    props+=("-p:StudioUpdateUrl=$STUDIO_UPDATE_URL")
fi

# The CUDA provider is part of the publish for the runtimes that have an NVIDIA driver (see below); -p:StudioCuda=false would leave it out.
# Trimming and native AOT stay off: Avalonia compiled bindings, System.CommandLine and the engine's reflection are not trim-safe yet.
# SharplightRequireFfmpeg makes the build fail when the FFmpeg libraries of the target are missing (src/Sharplight.Video).
dotnet publish "$repo/apps/Sharplight.Studio/Sharplight.Studio.csproj" -c Release -r "$rid" --self-contained \
    -p:PublishReadyToRun=true -p:SharplightRequireFfmpeg=true -p:SharplightFfmpegRid="$rid" ${props[@]+"${props[@]}"} -o "$publish"

# Sharplight.Audio's native library (built by native.yml into native/sharplight_audio/out/<rid>/) rides along under runtimes/<rid>/native/.
if ! ls "$publish/runtimes/$rid/native/"*sharplight_audio* >/dev/null 2>&1; then
    echo "the native audio library for $rid is missing from the publish output (build it with native/sharplight_audio/build.sh or download the native-audio artifacts into native/sharplight_audio/out)" >&2
    exit 1
fi

# Sharplight.Video's FFmpeg libraries (built by native.yml into native/ffmpeg/out/<rid>/) ride along the same way, with their license texts.
"$repo/packaging/check-ffmpeg.sh" "$publish" "$rid"

# The CUDA execution provider and NVRTC (Sharplight.Cuda, Sharplight.Cuda.Runtime) ship for linux-x64, linux-arm64 and win-x64 only: the publish
# above took them in (Sharplight.Studio.csproj, StudioCuda) and downloaded the pinned NVIDIA redistributables; NVIDIA's license and the notice go
# with them. check-cuda.sh also fails when another runtime (osx-arm64, win-arm64) carries any of it.
case "$rid" in
    linux-x64|linux-arm64|win-x64)
        cp "$repo/src/Sharplight.Cuda.Runtime/THIRD-PARTY-NOTICES.md" "$publish/THIRD-PARTY-NOTICES-Cuda.md"
        license=("$repo"/src/Sharplight.Cuda.Runtime/obj/cuda-redist/*/"$rid"/LICENSE-NVIDIA-CUDA.txt)
        if [ ! -f "${license[0]}" ]; then
            echo "the NVIDIA CUDA redistributables for $rid were not fetched (expected src/Sharplight.Cuda.Runtime/obj/cuda-redist/<version>/$rid/LICENSE-NVIDIA-CUDA.txt): the publish must build Sharplight.Cuda.Runtime with CudaTargetRid=$rid (StudioCuda=true in Studio.csproj, no -p:StudioCuda=false)" >&2
            exit 1
        fi
        cp "${license[0]}" "$publish/LICENSE-NVIDIA-CUDA.txt"
        ;;
esac
"$repo/packaging/check-cuda.sh" "$publish" "$rid"

# The experimental WebGPU provider and wgpu-native (Sharplight.WebGpu, Sharplight.WebGpu.Runtime, #2185) ship for linux-x64, linux-arm64,
# win-x64 and osx-arm64 (Sharplight.Studio.csproj, StudioWebGpu): the library must be in the publish, with its notice and licenses.
case "$rid" in
    linux-x64|linux-arm64|win-x64|osx-arm64)
        case "$rid" in
            win-*) wgpu=wgpu_native.dll ;;
            osx-*) wgpu=libwgpu_native.dylib ;;
            *) wgpu=libwgpu_native.so ;;
        esac
        if [ ! -f "$publish/$wgpu" ]; then
            echo "wgpu-native ($wgpu) is missing from $publish: the publish must build Sharplight.WebGpu.Runtime with WebGpuTargetRid=$rid (StudioWebGpu=true in Studio.csproj, no -p:StudioWebGpu=false)" >&2
            exit 1
        fi
        cp "$repo/src/Sharplight.WebGpu.Runtime/THIRD-PARTY-NOTICES.md" "$publish/THIRD-PARTY-NOTICES-WebGpu.md"
        cp "$repo/src/Sharplight.WebGpu.Runtime/LICENSE-wgpu-native-MIT.txt" "$repo/src/Sharplight.WebGpu.Runtime/LICENSE-wgpu-native-APACHE.txt" "$publish/"
        ;;
esac

cp "$repo/src/Sharplight.Audio/THIRD-PARTY-NOTICES.md" "$publish/THIRD-PARTY-NOTICES-Audio.md"
cp "$repo/src/Sharplight.Video/THIRD-PARTY-NOTICES.md" "$publish/THIRD-PARTY-NOTICES-Video.md"

args=(--packId SharplightStudio --packVersion "$version" --packDir "$publish" --runtime "$rid" --channel "$channel"
    --outputDir "$out" --packTitle "Sharplight Studio" --packAuthors "Sharplight contributors")
if [ -n "$notes" ]; then
    args+=(--releaseNotes "$notes")
fi

case "$rid" in
    win-*)
        # Setup.exe and a portable zip. Signing: vpk reads VPK_SIGN_TEMPLATE itself (for example an Azure Trusted Signing or
        # signtool command line); nothing is signed while it is unset.
        "$vpk" pack "${args[@]}" --mainExe sharplight-studio.exe --icon "$repo/apps/Sharplight.Studio/Assets/Icons/sharplight-studio.ico" \
            --shortcuts Desktop,StartMenuRoot
        ;;
    linux-*)
        # AppImage (the Velopack package that updates itself) plus a plain tar.gz of the same self-contained folder.
        "$vpk" pack "${args[@]}" --mainExe sharplight-studio --icon "$repo/packaging/linux/sharplight-studio.png" \
            --categories "Development;Science;ArtificialIntelligence"
        tar -C "$publish" -czf "$out/sharplight-studio-$version-$rid.tar.gz" .
        ;;
    osx-*)
        # .app bundle in a Velopack .pkg installer plus a zip. Metal + CPU only: MoltenVK must not come along (#661, docs/macos.md);
        # a publish with -p:SharplightBundleMoltenVK=true would add it, so refuse that here.
        if [ -n "$(find "$publish" -iname '*MoltenVK*' -print -quit)" ]; then
            echo "the publish output carries MoltenVK; the macOS Studio ships Metal + CPU only (do not pass -p:SharplightBundleMoltenVK=true)" >&2
            exit 1
        fi
        iconset="$work/sharplight-studio.iconset"
        mkdir -p "$iconset"
        for size in 16 32 128 256; do
            cp "$repo/apps/Sharplight.Studio/Assets/Icons/sharplight-studio-$size.png" "$iconset/icon_${size}x${size}.png"
        done
        iconutil -c icns "$iconset" -o "$work/sharplight-studio.icns"
        app_opts=(--mainExe sharplight-studio --icon "$work/sharplight-studio.icns" --bundleId com.infernitytech.sharplight.studio)
        mac=("${app_opts[@]}")
        # Signing: without a Developer ID identity (MACOS_SIGN_APP_IDENTITY) the bundle is sealed ad hoc ("-", #838): vpk then runs its own
        # `codesign --force --deep --options runtime --entitlements <vpk's .NET defaults> --sign -` on the .app before it builds the
        # portable zip, the .nupkg and the .pkg. Without any identity vpk skips codesign and ships the apphost's linker signature, which
        # claims resources the bundle does not seal: `codesign --verify --deep --strict` fails and Gatekeeper calls a downloaded copy
        # "damaged" instead of offering Open Anyway. MACOS_SIGN_APP_IDENTITY=none keeps that old unsealed state (diagnostics only).
        # The installer (.pkg) itself stays unsigned without MACOS_SIGN_INSTALL_IDENTITY (productsign has no ad-hoc form).
        app_identity="${MACOS_SIGN_APP_IDENTITY:--}"
        if [ "$app_identity" != none ]; then
            mac+=(--signAppIdentity "$app_identity")
        fi
        if [ -n "${MACOS_SIGN_INSTALL_IDENTITY:-}" ]; then
            mac+=(--signInstallIdentity "$MACOS_SIGN_INSTALL_IDENTITY")
        fi
        if [ -n "${MACOS_NOTARY_PROFILE:-}" ]; then
            mac+=(--notaryProfile "$MACOS_NOTARY_PROFILE")
        fi
        # Layout (#844): `vpk bundle` builds the .app, relocate-bundle-data.sh moves every non-Mach-O file of Contents/MacOS (managed
        # .dll, .json, assets, notices) to Contents/Resources/app behind symlinks, and `vpk pack` signs and packs that bundle as it is.
        # codesign keeps the signatures of non-Mach-O files in Contents/MacOS in xattrs, which the .nupkg (System.IO.Compression) drops:
        # a bundle installed or updated from it failed `codesign --verify --deep --strict`. Resources are sealed by hash and symlinks as
        # symlinks, which the .nupkg keeps ("<name>.__symlink" entries the updater turns back into links). See packaging/macos/.
        bundle_args=(--packId SharplightStudio --packVersion "$version" --packDir "$publish" --runtime "$rid" --channel "$channel"
            --outputDir "$work/bundle" --packTitle "Sharplight Studio" --packAuthors "Sharplight contributors" "${app_opts[@]}")
        rm -rf "$work/bundle"
        "$vpk" bundle "${bundle_args[@]}"
        app=("$work/bundle"/*.app)
        if [ ! -d "${app[0]}" ]; then
            echo "vpk bundle made no .app in $work/bundle" >&2
            exit 1
        fi
        # vpk writes its own Info.plist: add build-app.sh's LSEnvironment (MallocSpaceEfficient=1, #902, docs/macos.md "Freed memory and
        # MallocSpaceEfficient") before vpk pack seals the bundle.
        plutil -replace LSEnvironment -json "$(plutil -extract LSEnvironment json -o - "$repo/packaging/macos/Info.plist")" "${app[0]}/Contents/Info.plist"
        "$repo/packaging/macos/relocate-bundle-data.sh" "${app[0]}"
        args_app=()
        for ((i = 0; i < ${#args[@]}; i++)); do
            if [ "${args[$i]}" = --packDir ]; then
                args_app+=(--packDir "${app[0]}")
                i=$((i + 1))
            else
                args_app+=("${args[$i]}")
            fi
        done
        "$vpk" pack "${args_app[@]}" "${mac[@]}"
        ;;
    *)
        echo "Unsupported runtime identifier: $rid" >&2
        exit 2
        ;;
esac

ls -la "$out"
