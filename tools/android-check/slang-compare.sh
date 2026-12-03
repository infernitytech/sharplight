#!/usr/bin/env bash
# tools/android-check/slang-compare.sh DUMP_DIR HOST_SMOKE HOST_LIBRARY BIONIC_SMOKE BIONIC_LIBRARY [RUNNER...]
#
# Compiles every kernel of a SHARPLIGHT_DUMP_KERNELS folder (`<name>_<entry>_<key>.slang`, first line `// macros: ...`) with the desktop
# Slang (HOST_SMOKE = tools/android-check/slang-smoke.cpp built for the host, HOST_LIBRARY = the SlangShaderSharp package's
# libslang-compiler.so) and with the Android build (BIONIC_SMOKE built with the NDK, BIONIC_LIBRARY = tools/android-check/build-slang.sh's
# output), and requires the same SPIR-V bytes (#849). RUNNER runs the bionic program: e.g. `qemu-aarch64-static -cpu max -L <termux rootfs>`
# for arm64 on an x86-64 host, or nothing for an x86_64 program linked with --dynamic-linker=<termux rootfs>/system/bin/linker64 (and
# LD_LIBRARY_PATH=<rootfs>/system/lib64, e.g. `env LD_LIBRARY_PATH=...` as RUNNER). Only SPIR-V dumps count (the .spv next to the
# .slang); the include files come from src/Sharplight.Shaders/Kernels.
# SLANG_COMPARE_SAMPLE=N compares N dumps spread evenly over the sorted list instead of all (CI: one bionic run per kernel in a container,
# .github/workflows/android.yml).
set -euo pipefail
[[ $# -ge 5 ]] || { sed -n '2,14p' "$0" >&2; exit 2; }
dump="$1" host_smoke="$2" host_lib="$3" bionic_smoke="$4" bionic_lib="$5"
shift 5
kernels="$(cd "$(dirname "$0")/../../src/Sharplight.Shaders/Kernels" && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/k"
cp "$kernels"/*.slang "$work/k/"
same=0 different=0 failed=0
# Compute entry points of the kernel sources: a dump is `<name>_<entry>_<key>` and both parts may hold underscores, so the entry is the
# longest suffix of `<name>_<entry>` that is one of these.
entries=" $(grep -h -A4 '\[shader("compute")\]' "$kernels"/*.slang | sed -n 's/^ *void  *\([A-Za-z0-9_]*\) *(.*/\1/p' | sort -u | tr '\n' ' ') "

# One dump: 0 identical, 1 different, 2 failed. The dump is compiled as a module of its own (its source without the macros line) in a
# copy of the kernel folder, as SlangCompiler links it from its source text with the kernels as search path.
compare() {
    local source="$1" name stem entry="" candidate i
    name=$(basename "${source%.slang}")
    stem="${name%_*}"
    IFS=_ read -r -a parts <<< "$stem"
    for ((i = 1; i < ${#parts[@]}; i++)); do
        candidate=$(IFS=_; echo "${parts[*]:i}")
        if [[ "$entries" == *" $candidate "* ]]; then entry="$candidate"; break; fi
    done
    [[ -n "$entry" ]] || { echo "slang-compare: no entry point in $name" >&2; return 2; }
    read -r -a macros <<< "$(head -1 "$source" | sed 's#^// macros: ##')"
    tail -n +2 "$source" > "$work/k/sharplight_dump.slang"
    if ! "$host_smoke" "$host_lib" "$work/k" sharplight_dump "$entry" "$work/host.spv" "${macros[@]}" > "$work/host.log" 2>&1; then
        echo "slang-compare: $name: the desktop Slang failed: $(grep -m 3 'error' "$work/host.log")" >&2; return 2
    fi
    if ! "${runner[@]}" "$bionic_smoke" "$bionic_lib" "$work/k" sharplight_dump "$entry" "$work/bionic.spv" "${macros[@]}" > "$work/bionic.log" 2>&1; then
        echo "slang-compare: $name: the Android Slang failed: $(grep -m 3 'error' "$work/bionic.log")" >&2; return 2
    fi
    if ! cmp -s "$work/host.spv" "$work/bionic.spv"; then
        echo "slang-compare: $name: different SPIR-V ($(stat -c %s "$work/host.spv") vs $(stat -c %s "$work/bionic.spv") bytes)" >&2; return 1
    fi
}

runner=("$@")
sources=()
for source in "$dump"/*.slang; do
    if [[ -f "${source%.slang}.spv" ]]; then sources+=("$source"); fi
done
sample=${SLANG_COMPARE_SAMPLE:-0}
if (( sample > 0 && ${#sources[@]} > sample )); then
    picked=()
    for ((i = 0; i < sample; i++)); do picked+=("${sources[i * ${#sources[@]} / sample]}"); done
    echo "slang-compare: $sample of ${#sources[@]} SPIR-V dumps"
    sources=("${picked[@]}")
fi
for source in "${sources[@]}"; do
    status=0
    compare "$source" || status=$?
    case $status in
        0) same=$((same + 1)) ;;
        1) different=$((different + 1)) ;;
        *) failed=$((failed + 1)) ;;
    esac
done
echo "slang-compare: $same kernels identical, $different different, $failed failed"
[[ $different -eq 0 && $failed -eq 0 && $same -gt 0 ]]
