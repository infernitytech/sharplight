#!/usr/bin/env bash
# tools/android-check/bionic-run.sh PROGRAM [ARGS...]
#
# Runs a linux-bionic (Android) executable on a Linux host, in Android's user space: the termux/termux-docker image of the host's
# architecture holds Android's /system (bionic's linker64, libc, libm, libdl, liblog, libz), so a NativeAOT linux-bionic-* program and
# the C API library run there on the host's kernel and CPU, without an emulator (#708, docs/android.md "Build"). The kernel is the host's,
# not Android's: what it checks is the bionic build, its libraries and the CPU kernels (sdot on an arm64 host), not Android's sysfs or
# SELinux policy (the emulator job of .github/workflows/android.yml does that).
#
# The working directory, /tmp, $RUNNER_TEMP and BIONIC_MOUNTS (space-separated folders) are mounted at the same paths; HOME, TMPDIR,
# LD_LIBRARY_PATH and every SHARPLIGHT_* variable are passed on. The program runs as the calling user.
#
#   CONTAINER_ENGINE=docker|podman   default: docker if present, else podman
#   BIONIC_ARCH=aarch64|x86_64       default: the host's (uname -m)
#   BIONIC_QEMU=<qemu-aarch64>       instead of a container: run through qemu user mode with BIONIC_ROOTFS=<the image's files> as
#                                    sysroot (an x86-64 host without binfmt for aarch64; `podman export` of the image gives the files)
set -euo pipefail
[[ $# -ge 1 ]] || { echo "usage: bionic-run.sh PROGRAM [ARGS...]" >&2; exit 2; }

if [[ -n "${BIONIC_QEMU:-}" ]]; then
    [[ -d "${BIONIC_ROOTFS:-}/system/bin" ]] || { echo "bionic-run: BIONIC_ROOTFS has no system/bin" >&2; exit 2; }
    exec "$BIONIC_QEMU" -cpu max -L "$BIONIC_ROOTFS" "$@"
fi

arch="${BIONIC_ARCH:-$(uname -m)}"
case "$arch" in
    aarch64 | arm64) arch=aarch64 ;;
    x86_64 | amd64) arch=x86_64 ;;
    *) echo "bionic-run: no Android image for $arch" >&2; exit 2 ;;
esac
image="docker.io/termux/termux-docker:$arch"
engine="${CONTAINER_ENGINE:-$(command -v docker > /dev/null && echo docker || echo podman)}"

args=(run --rm -i --network none --user "$(id -u):$(id -g)" -w "$PWD")
if [[ "$engine" == podman ]]; then args+=(--userns=keep-id --security-opt label=disable); fi
read -r -a extra_mounts <<< "${BIONIC_MOUNTS:-}"
declare -A mounted=()
for folder in "$PWD" /tmp "${RUNNER_TEMP:-}" "${extra_mounts[@]}"; do
    if [[ -n "$folder" && -d "$folder" && -z "${mounted[$folder]:-}" ]]; then
        mounted[$folder]=1
        args+=(-v "$folder:$folder")
    fi
done
for name in HOME TMPDIR LD_LIBRARY_PATH $(compgen -e | grep '^SHARPLIGHT_' || true); do
    if [[ -n "${!name+set}" ]]; then args+=(-e "$name=${!name}"); fi
done
# The image's entry point runs a non-root user's command as is (Android's /system/bin is on its PATH). The engine itself runs with the
# user's own home: rootless podman keeps its images there, and callers (tools/c-api-check/run.sh) point HOME at a folder they check.
HOME="$(getent passwd "$(id -u)" | cut -d: -f6)" exec "$engine" "${args[@]}" "$image" "$@"
