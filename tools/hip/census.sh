#!/usr/bin/env bash
# HIP kernel census (#2034): compiles every Slang kernel of a kernel dump (SHARPLIGHT_DUMP_KERNELS=<dir> of any provider's run, e.g.
# a CUDA or Vulkan test suite) for AMD GPU architectures through Slang's CUDA C++, the HIP prelude and hiprtc, and counts the failures
# by their first error. hiprtc compiles one kernel at a time per process, so the kernels are split over SHARDS test processes.
#
#   SHARPLIGHT_HIP_RUNTIME_DIR=<dir with libhiprtc.so.7> tools/hip/census.sh <dump dir> [out dir]
#
# Environment: SHARDS (default: processors / 4), ARCH (default gfx1100,gfx942), PER_ENTRY (kernels per file and entry point,
# default all). Writes <out>/census.tsv (architecture, dump file, kernel, ok or cause) and <out>/census.md (the summary).
# Build first: dotnet build tests/Sharplight.Hip.Tests -c Release.
set -euo pipefail
dump=${1:?kernel dump directory}
out=${2:-${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/hip-census}
shards=${SHARDS:-$(( $(nproc) / 4 ))}
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
rm -f "$out"/shard-*.tsv
pids=()
for ((i = 0; i < shards; i++)); do
    SHARPLIGHT_HIP_CENSUS_DIR=$dump SHARPLIGHT_HIP_CENSUS_SHARD=$i/$shards SHARPLIGHT_HIP_CENSUS_ARCH=${ARCH:-gfx1100,gfx942} \
    SHARPLIGHT_HIP_CENSUS_PER_ENTRY=${PER_ENTRY:-0} SHARPLIGHT_HIP_CENSUS_TSV=$out/shard-$i.tsv SHARPLIGHT_COMPILE_THREADS=2 \
        nice -n 19 dotnet run --project "$root/tests/Sharplight.Hip.Tests" -c Release --no-build -- \
        -method "*CompilesTheKernelsOfADumpDirectory" > "$out/shard-$i.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
cat "$out"/shard-*.tsv > "$out/census.tsv"
python3 - "$out/census.tsv" > "$out/census.md" <<'PY'
import collections, sys
rows = [line.rstrip("\n").split("\t") for line in open(sys.argv[1]) if line.strip()]
for arch in sorted({r[0] for r in rows}):
    mine = [r for r in rows if r[0] == arch]
    failed = [r for r in mine if r[3] != "ok"]
    print(f"## {arch}: {len(mine) - len(failed)} of {len(mine)} kernels compile, {len(failed)} fail\n")
    if failed:
        print("| Failures | Cause | Kernels (failed / dumped) |\n| ---: | --- | --- |")
        total = collections.Counter(r[2] for r in mine)
        for cause, group in sorted(collections.Counter(r[3] for r in failed).items(), key=lambda kv: -kv[1]):
            kernels = collections.Counter(r[2] for r in failed if r[3] == cause)
            names = ", ".join(f"{k} {n}/{total[k]}" for k, n in sorted(kernels.items()))
            print(f"| {group} | `{cause.replace('|', '/')}` | {names} |")
        print()
PY
cat "$out/census.md"
exit $status
