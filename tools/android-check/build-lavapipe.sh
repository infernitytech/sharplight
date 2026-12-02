#!/usr/bin/env bash
# Builds Mesa's lavapipe (llvmpipe Vulkan) from source without root, for AndroidProfileDeviceTests at 16 lanes (#761):
# Mesa before 27.0 aborts at LP_NATIVE_VECTOR_WIDTH=512 ("stack smashing detected" in lp_bld_nir_soa.c's lp_build_pack;
# fixed by Mesa commit 06cfd2aee). Fedora only: the -devel headers come from `dnf download` + rpm2cpio, the libraries are
# the installed ones (llvm-libs, libdrm, expat, zlib, libxml2), LLVM is linked statically from llvm-static.
#
#   tools/android-check/build-lavapipe.sh [work dir (~/scratch/lavapipe)] [mesa ref (main)]
#   VK_DRIVER_FILES=<work>/inst/share/vulkan/icd.d/lvp_icd.x86_64.json LP_NATIVE_VECTOR_WIDTH=512 \
#     dotnet Sharplight.Vulkan.Tests.dll -class Sharplight.Vulkan.Tests.AndroidProfileDeviceTests
#
# Needs git, meson, ninja, uv, bison, flex, glslangValidator, gcc; ~5 min on 16 cores. Built with assertions and the stack protector.
set -euo pipefail
work=${1:-$HOME/scratch/lavapipe}
ref=${2:-main}
mkdir -p "$work"/rpms "$work"/sysroot
work=$(cd "$work" && pwd)
llvm_major=$(rpm -q --qf '%{VERSION}\n' llvm-libs | head -1 | cut -d. -f1)

cd "$work"/rpms
dnf download --assumeno --disablerepo="*" --enablerepo=fedora,updates --arch x86_64 llvm-devel llvm-static libdrm-devel expat-devel zlib-ng-compat-devel >/dev/null
cd "$work"/sysroot
for f in "$work"/rpms/*.x86_64.rpm; do rpm2cpio "$f" | cpio -idmu --quiet; done
# The -devel .so links name versions of their own (expat-devel can be newer than the installed expat): point each one at the
# installed library instead. llvm-config's static libraries also ask for -lxml2.
for l in usr/lib64/*.so; do
  lib=$(ls /usr/lib64/"$(basename "$l")".* 2>/dev/null | head -1)
  [ -n "$lib" ] && ln -sfn "$lib" "$l"
done
ln -sfn "$(ls /usr/lib64/libxml2.so.* | head -1)" usr/lib64/libxml2.so
sed -i "s#^prefix=/usr#prefix=$PWD/usr#; s#^libdir=/usr#libdir=$PWD/usr#; s#^includedir=/usr#includedir=$PWD/usr#" usr/lib64/pkgconfig/*.pc
printf "[binaries]\nllvm-config = '%s'\n" "$PWD/usr/lib64/llvm$llvm_major/bin/llvm-config" > "$work"/llvm.ini

[ -d "$work"/venv ] || uv venv -q "$work"/venv
VIRTUAL_ENV="$work"/venv uv pip install -q mako pyyaml packaging
[ -d "$work"/mesa/.git ] || git init -q "$work"/mesa
git -C "$work"/mesa fetch -q --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git "$ref" && git -C "$work"/mesa checkout -q FETCH_HEAD

export PATH="$work/venv/bin:$PATH" PKG_CONFIG_PATH="$work/sysroot/usr/lib64/pkgconfig" CPATH="$work/sysroot/usr/include" \
       LIBRARY_PATH="$work/sysroot/usr/lib64"
hardening="-fstack-protector-strong -D_FORTIFY_SOURCE=3"
cd "$work"/mesa
rm -rf build
meson setup build --native-file "$work"/llvm.ini --prefix "$work"/inst -Dbuildtype=debugoptimized -Db_ndebug=false \
  -Dc_args="$hardening" -Dcpp_args="$hardening" -Dvulkan-drivers=swrast -Dgallium-drivers=llvmpipe -Dplatforms= \
  -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dllvm=enabled \
  -Dshared-llvm=disabled -Dvalgrind=disabled -Dlibunwind=disabled -Dzstd=disabled >/dev/null
nice -n 10 ninja -C build >/dev/null
ninja -C build install >/dev/null
echo "$work/inst/share/vulkan/icd.d/lvp_icd.x86_64.json ($(git log -1 --format='%h %cs'))"
