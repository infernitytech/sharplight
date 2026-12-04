#!/usr/bin/env python3
"""Lists optimized CPU-kernel methods that still call vector helpers out of line (#1443).

An AggressiveOptimization kernel with a loop per vector width (512 / 256 / 128) can run out of the JIT's inline budget on
its later loops; the helpers it should have inlined (VectorExp, VectorActivations, Vec128, Vector128.*, ...) then become
calls per vector (#1441, #1443; docs/notes/cpu-kernels.md). Produce a listing with every method optimized at once and one
JIT thread writing, then run this script over it:

    VK_DRIVER_FILES=/nonexistent.json CUDA_VISIBLE_DEVICES='' DOTNET_ProcessorCount=1 DOTNET_TieredCompilation=0 \\
      DOTNET_JitDisasm='Sharplight.Cpu.*:*' DOTNET_JitStdOutFile=$SHARPLIGHT_SCRATCH/cpu.asm \\
      dotnet tests/Sharplight.Cpu.Tests/bin/Release/net11.0/Sharplight.Cpu.Tests.dll -parallel none
    python3 tools/jit-call-audit.py $SHARPLIGHT_SCRATCH/cpu.asm

Without DOTNET_ProcessorCount=1 / -parallel none, concurrent JIT threads interleave their listings in the file. Vector256 /
Vector512 calls are expected on Arm64 (not hardware accelerated there; those loops do not run). Test methods are skipped.
Exit code 1 when a method was listed.
"""

import collections
import re
import sys

SUSPECT = re.compile(
    r"VectorExp:|VectorActivations:|Vec128:|Vec256:|Vec512:|ErfFastV|ErfV|SiluV|"
    r"System\.Runtime\.Intrinsics\.Vector(64|128|256|512)(`1)?:"
)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    found = 0
    for block in re.split(r"(?=; Assembly listing for method )", text):
        header = re.match(r"; Assembly listing for method (\S+) \(([^)]*)\)", block)
        if not header or ".Tests." in header.group(1):
            continue
        tier = header.group(2)
        if "Tier0" in tier and "FullOpts" not in tier:
            continue
        calls = collections.Counter(
            c for c in re.findall(r"blr\s+\S+.*?// code for (\S+)", block) if "CORINFO" not in c and SUSPECT.search(c)
        )
        if not calls:
            continue
        found += 1
        print(f"{header.group(1)} ({tier})")
        for callee, count in calls.most_common():
            print(f"    {count} x {callee}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
