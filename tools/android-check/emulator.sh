#!/usr/bin/env bash
# tools/android-check/emulator.sh OUT_DIR — the Android emulator part of .github/workflows/android.yml (#708), run by
# reactivecircus/android-emulator-runner while an emulator is up (adb on PATH, one device). Everything runs as adb's shell user in
# /data/local/tmp, so Android's kernel, sysfs view and SELinux policy apply (what the container check of bionic-run.sh cannot show).
#
#   CHECK=<Sharplight.AndroidCheck for the emulator's ABI>   runs the CPU check (LLM + ONNX), result OUT_DIR/android.json
#   CHECK_ARM64=<the linux-bionic-arm64 build>               optional, on an x86_64 image: tried through the image's native bridge
#                                                            (ARM translation); a failure is only a warning
#   C_API_LIB=<package lib/> C_API_HOST=<smoke executable>   the C API smoke test (tools/c-api-check/smoke.c) on the CPU
#   MODEL=<GGUF chat model> ONNX="<model.onnx> ..."          the inputs; HEADER=<GGUF header fixture> for the smoke test
set -uo pipefail
out="$1"
mkdir -p "$out"
dir=/data/local/tmp/sharplight
failures=0
note() { echo "::notice title=android-check emulator::$*"; }

adb shell "rm -rf $dir; mkdir -p $dir/home $dir/storage $dir/lib $dir/host"
note "device: $(adb shell getprop ro.product.model | tr -d '\r'), Android $(adb shell getprop ro.build.version.release | tr -d '\r') (API $(adb shell getprop ro.build.version.sdk | tr -d '\r')), ABIs $(adb shell getprop ro.product.cpu.abilist | tr -d '\r'), native bridge '$(adb shell getprop ro.dalvik.vm.native.bridge | tr -d '\r')', $(adb shell nproc | tr -d '\r') CPUs, kernel $(adb shell uname -r | tr -d '\r')"
# What the shell user may read of the CPU topology (CpuTopology: capacities, frequencies, caches).
note "sysfs: cpu0 cpu_capacity $(adb shell 'cat /sys/devices/system/cpu/cpu0/cpu_capacity 2>&1' | tr -d '\r'), cpuinfo_max_freq $(adb shell 'cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq 2>&1' | tr -d '\r'), L3 $(adb shell 'cat /sys/devices/system/cpu/cpu0/cache/index3/size 2>&1' | tr -d '\r')"

# The virtual CPU's x86-64-v3 sets (the linux-bionic-x64 build needs v2 only since #797) and the memory the shell user's process sees.
note "cpu: $(adb shell 'grep -m1 "model name" /proc/cpuinfo' | tr -d '\r' | sed 's/.*: //'), v3 flags present: $(adb shell 'grep -m1 "^flags" /proc/cpuinfo' | tr -d '\r' | tr ' ' '\n' | grep -xE 'avx|avx2|fma|f16c|bmi1|bmi2|movbe|abm|avx512f' | tr '\n' ' '); $(adb shell 'grep -E "^(MemTotal|MemAvailable)" /proc/meminfo' | tr -d '\r' | tr -s ' ' | tr '\n' ' '); cgroup $(adb shell 'cat /proc/self/cgroup 2>&1 | head -3' | tr -d '\r' | tr '\n' ' ')"

model_args=()
adb push "$MODEL" "$dir/model.gguf" > /dev/null
model_args+=(--llm "$dir/model.gguf")
for onnx in ${ONNX:-}; do
    adb push "$onnx" "$dir/$(basename "$onnx")" > /dev/null
    model_args+=(--onnx "$dir/$(basename "$onnx")")
done

if [[ -n "${CHECK:-}" ]]; then
    adb push "$CHECK" "$dir/check" > /dev/null
    adb shell "chmod 755 $dir/check"
    if adb shell "cd $dir && HOME=$dir/home ./check $dir/android.json ${model_args[*]}" 2>&1 | tee "$out/check.txt"; [[ ${PIPESTATUS[0]} -eq 0 ]]; then
        adb pull "$dir/android.json" "$out/android.json" > /dev/null
        # The check's own lines (CPU, the memory the planner sees, the LLM's time and text, ONNX), readable without a token.
        note "x86_64 check: $(grep '^android-check: ' "$out/check.txt" | tr -d '\r' | sed 's/^android-check: //' | cut -c1-300 | tr '\n' '|' | sed 's/|/ | /g')"
    else
        echo "::error title=android-check emulator::Sharplight.AndroidCheck failed on the emulator: $(tail -3 "$out/check.txt" | tr -d '\r' | tr '\n' ' ' | cut -c1-600)"
        failures=$((failures + 1))
    fi
fi

if [[ -n "${CHECK_ARM64:-}" ]]; then
    adb push "$CHECK_ARM64" "$dir/check-arm64" > /dev/null
    adb shell "chmod 755 $dir/check-arm64"
    if adb shell "cd $dir && HOME=$dir/home ./check-arm64 $dir/android-arm64.json ${model_args[*]}"; then
        adb pull "$dir/android-arm64.json" "$out/android-arm64.json" > /dev/null
        note "the linux-bionic-arm64 build ran through the native bridge"
    else
        echo "::warning title=android-check emulator::the linux-bionic-arm64 build did not run on this image (no native bridge for adb shell programs)"
    fi
fi

if [[ -n "${C_API_LIB:-}" && -n "${C_API_HOST:-}" ]]; then
    adb push "$C_API_LIB/libSharplight.Native.so" "$dir/lib/" > /dev/null
    adb push "$C_API_HOST" "$dir/host/smoke" > /dev/null
    adb push "$HEADER" "$dir/header.gguf" > /dev/null
    adb shell "chmod 755 $dir/host/smoke"
    # The host's RUNPATH is the build machine's: the emulator finds the library through LD_LIBRARY_PATH.
    if adb shell "cd $dir/host && HOME=$dir/home LD_LIBRARY_PATH=$dir/lib ./smoke $dir/storage $dir/header.gguf $dir/model.gguf cpu" > "$out/smoke.txt" 2>&1; then
        tail -3 "$out/smoke.txt"
        note "C API smoke test passed: $(grep -m1 '^chat:' "$out/smoke.txt" | cut -c1-200)"
    else
        tail -40 "$out/smoke.txt"
        echo "::error title=android-check emulator::C API smoke test failed: $(grep -vE '^(log|invalid_argument|cancelled)' "$out/smoke.txt" | tail -1 | cut -c1-300)"
        failures=$((failures + 1))
    fi
fi

exit $((failures > 0))
