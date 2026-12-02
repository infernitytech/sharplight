#!/usr/bin/env bash
# CPU prefill and decode of a NativeAOT CLI on Arm64 by IlcInstructionSet (#707), against the JIT, one ::notice per model.
#
# usage: aot_isa_bench.sh Sharplight.Cli.dll "TITLE SUFFIX" MODEL.gguf...
#
# Publishes samples/Sharplight.Cli with NativeAOT twice for RID (default linux-arm64): with ILC's default Arm64 instruction set (armv8.0
# plus run-time checks of its optimistic sets, which include dotprod and rdma; Sharplight.Cpu.targets sets nothing on Arm64) and with
# IlcInstructionSet=armv8.2-a,dotprod (Dp / Rdm compile-time true). Fails when the default build does not select the neondot tier on a
# CPU with asimddp: that would mean ILC made Dp.IsSupported constant-false. Then 2 alternating rounds of `--cpu --bench 128` per build and
# the JIT CLI; the notice carries each run's prefill median of 5 and decode median (tok/s). Needs clang (NativeAOT's linker) on the host.
set -uo pipefail
cli=$1
suffix=$2
shift 2
cd "$(dirname "$0")/../.."
source tools/aot-check/publish.sh
export RID="${RID:-linux-arm64}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT

for build in default v82dot; do
    # MSBuild splits -p: values at commas (MSB1006 "Property is not valid. Switch: dotprod", the first main run 46820010803): %2C.
    extra=(); [[ $build == v82dot ]] && extra=(-p:IlcInstructionSet=armv8.2-a%2Cdotprod)
    if ! publish_aot samples/Sharplight.Cli "$out/$build" -p:PublishAot=true "${extra[@]}" > /dev/null; then
        tail -20 "$out/$build.log"
        # Job logs aren't readable anonymously: the annotation carries the log's error lines (or its tail).
        errors=$(grep -E 'error|warning IL' "$out/$build.log" | sort -u | tail -8)
        [[ -z "$errors" ]] && errors=$(tail -8 "$out/$build.log")
        errors=$(cut -c1-400 <<< "$errors" | sed -e 's/%/%25/g' | sed -e ':a;N;$!ba;s/\n/%0A/g')
        echo "::error title=aot-isa $suffix::NativeAOT publish ($build) failed%0A$errors"
        exit 1
    fi
done

isa() { "$@" --devices | sed -nE 's/.*isa=([a-z0-9]+).*/\1/p' | head -n 1; }
default_isa="$(isa "$out/default/sharplight")"
v82_isa="$(isa "$out/v82dot/sharplight")"
jit_isa="$(isa dotnet "$cli")"
echo "aot-isa: CPU tier JIT $jit_isa, AOT default $default_isa, AOT armv8.2-a,dotprod $v82_isa"
status=0
if grep -qw asimddp /proc/cpuinfo 2>/dev/null && [[ "$default_isa" != neondot ]]; then
    echo "::error title=aot-isa $suffix::the AOT build with ILC's default instruction set runs $default_isa, not neondot (Dp.IsSupported false?)"
    status=1
fi

bench() {  # label command...
    local label=$1 line prefill decode
    shift
    line=$("$@" --cpu --bench 128 2>&1 | grep -m1 'prefill median of')
    prefill=$(grep -oE 'prefill median of [0-9]+: [0-9.]+ ms = [0-9.]+ tok/s' <<< "$line" | grep -oE '[0-9.]+ tok/s')
    decode=$(grep -oE 'decode: best [0-9.]+, median [0-9.]+' <<< "$line" | grep -oE '[0-9.]+$')
    echo "$label: prefill ${prefill:-?} (median of 5), decode ${decode:-?} tok/s"
}

for model in "$@"; do
    name=$(basename "$model" .gguf)
    notes="tiers: JIT $jit_isa, AOT default $default_isa, AOT armv8.2-a,dotprod $v82_isa"
    for round in 1 2; do
        for variant in default v82dot jit; do
            case $variant in
                default) line=$(bench "AOT default r$round" "$out/default/sharplight" "$model") ;;
                v82dot) line=$(bench "AOT armv8.2-a,dotprod r$round" "$out/v82dot/sharplight" "$model") ;;
                jit) line=$(bench "JIT r$round" dotnet "$cli" "$model") ;;
            esac
            echo "$name $line"
            notes="$notes%0A$line"
        done
    done
    echo  # a ::notice must start a line
    echo "::notice title=aot-isa $name $suffix::$notes"
done
exit $status
