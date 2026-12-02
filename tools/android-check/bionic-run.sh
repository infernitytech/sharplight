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
base="docker.io/termux/termux-docker:$arch"
engine_command="${CONTAINER_ENGINE:-$(command -v docker > /dev/null && echo docker || echo podman)}"
# The engine runs with the user's own home: rootless podman keeps its images there, and callers (tools/c-api-check/run.sh) point HOME at
# a folder they check.
engine_home="$(getent passwd "$(id -u)" | cut -d: -f6)"
engine() { HOME="$engine_home" "$engine_command" "$@"; }

# The image's whole rootfs belongs to its system user 1000:1000 (/system is a link to $PREFIX/opt/aosp), with files only that
# user may read: as any other uid bionic's linker cannot read /system/etc/ld.config.txt nor load libc++.so for /system/bin/sh
# (android.yml's first runs: the runner is uid 1001; locally podman's keep-id with uid 1000 hid it, #797). So the program runs in a copy
# of the image whose /system tree everyone may read, made once per base image (tagged by its id) as root.
engine image inspect "$base" > /dev/null 2>&1 || engine pull -q "$base" > /dev/null
base_id="$(engine image inspect -f '{{.Id}}' "$base")"
base_id="${base_id#sha256:}"
# The suffix is the version of the preparation below (a new one makes new images).
image="localhost/sharplight-bionic:$arch-${base_id:0:12}-2"
# The image's /entrypoint.sh asks $PREFIX/bin/id (termux's, readable by 1000 only: "/entrypoint.sh[9]: id: not found" on stderr, #851)
# whether it runs as root, to switch to the system user; any other user's command runs as is. The prepared image's entry point does
# just that, with /system/bin/sh.
entrypoint='#!/system/bin/sh
[ $# -ge 1 ] || set -- login
exec "$@"
'
if ! engine image inspect "$image" > /dev/null 2>&1; then
    prep="sharplight-bionic-prep-$$"
    # Readable /system tree, and every folder above its target searchable (/data and /data/data are 771 as on a device).
    engine run --name "$prep" --user 0 --network none --entrypoint /system/bin/sh "$base" -c \
        'set -e; printf "%s" "$1" > /sharplight-entrypoint.sh; chmod 755 /sharplight-entrypoint.sh
         d=$(readlink -f /system); chmod -R a+rX "$d"; while [ "${d%/*}" != "" ]; do d=${d%/*}; chmod a+x "$d"; done' sh "$entrypoint" >&2 \
        || { engine rm -f "$prep" > /dev/null 2>&1; echo "bionic-run: could not prepare $base" >&2; exit 1; }
    engine commit --change 'ENTRYPOINT ["/sharplight-entrypoint.sh"]' --change 'CMD ["login"]' "$prep" "$image" > /dev/null
    engine rm "$prep" > /dev/null
fi

args=(run --rm -i --network none --user "$(id -u):$(id -g)" -w "$PWD")
if [[ "$engine_command" == podman ]]; then args+=(--userns=keep-id --security-opt label=disable); fi
# termux-docker: Arm containers may need the personality() calls docker's default seccomp profile refuses (its README).
if [[ "$arch" == aarch64 ]]; then args+=(--security-opt seccomp=unconfined); fi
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
# The prepared entry point runs the command as is (Android's /system/bin is on its PATH).
HOME="$engine_home" exec "$engine_command" "${args[@]}" "$image" "$@"
