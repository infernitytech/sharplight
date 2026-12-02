# Sourced by run.sh and cli.sh: publish_aot PROJECT OUTPUT_DIR [dotnet arguments] publishes with NativeAOT for RID (default linux-x64)
# and fails on any trim/AOT warning (IL2xxx/IL3xxx). On macOS, AOT_CODESIGN=ENTITLEMENTS.plist (or AOT_CODESIGN=none: no entitlements)
# then signs the output ad hoc with the hardened runtime (codesign.sh). Linux: AOT_SYSROOT=<folder> links against that sysroot with lld
# (-p:SysRoot -p:LinkerFlavor=lld), e.g. the glibc 2.27 one of sysroot.py, so the output runs on older distributions than the build machine.
# Android (RID linux-bionic-arm64 / linux-bionic-x64, #708): the NDK's clang must be first on PATH
# ($ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin); .NET marks the RID unsupported and has no ILCompiler package of its own
# for it, hence DisableUnsupportedError and PublishAotUsingRuntimePack (docs/android.md "Build").
publish_aot() {
    local project="$1" output="$2" log warnings
    shift 2
    local extra=("$@")
    if [[ -n "${CPP_LINKER:-}" ]]; then extra+=("-p:CppCompilerAndLinker=$CPP_LINKER"); fi
    if [[ -n "${AOT_SYSROOT:-}" ]]; then extra+=("-p:SysRoot=$AOT_SYSROOT" "-p:LinkerFlavor=lld"); fi
    if [[ "${RID:-}" == linux-bionic-* ]]; then extra+=("-p:DisableUnsupportedError=true" "-p:PublishAotUsingRuntimePack=true"); fi
    mkdir -p "$output"
    log="$output.log"
    # ${extra[@]+...}: macOS's bash 3.2 calls an empty array unbound under set -u (#687).
    dotnet publish "$project" -c Release -r "${RID:-linux-x64}" -o "$output" ${extra[@]+"${extra[@]}"} 2>&1 | tee "$log" || return 1
    # bash 3.2 went on after such an expansion error without running the pipeline (macos.yml run 46820010803).
    [[ -s "$log" ]] || { echo "aot-check: dotnet publish did not run" >&2; return 1; }
    # The analyzers print "warning IL2026", ILC "Trim analysis warning IL2026" / "AOT analysis warning IL3050".
    warnings="$(grep -E 'warning IL[0-9]+' "$log" | sed -E 's/ \[[^]]*\]$//' | sort -u || true)"
    if [[ -n "$warnings" ]]; then
        echo "$warnings"
        echo "aot-check: $(echo "$warnings" | wc -l) trim/AOT warning(s)" >&2
        return 1
    fi
    if [[ -n "${AOT_CODESIGN:-}" ]]; then
        if [[ "$AOT_CODESIGN" == none ]]; then
            "$(dirname "${BASH_SOURCE[0]}")/codesign.sh" "$output"
        else
            "$(dirname "${BASH_SOURCE[0]}")/codesign.sh" "$output" "$AOT_CODESIGN"
        fi
    fi
}
