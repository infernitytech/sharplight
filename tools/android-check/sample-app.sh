#!/usr/bin/env bash
# tools/android-check/sample-app.sh APK OUT_DIR — the sample app's self-test on the emulator (#709, samples/android, docs/android.md
# "Sample app"), run by .github/workflows/android.yml while an emulator is up (adb on PATH, one device).
#
# Installs the APK, starts it once so Android creates its external files folder, pushes the models there (SAMPLE_ONNX = mnist-12.onnx,
# SAMPLE_LLM = SmolLM2-135M-Instruct-Q8_0.gguf; the app downloads what is missing), starts MainActivity with the extra `selftest` and
# waits for its "selftest done" / "selftest failed" line in logcat (tag SharplightSample). Passes when the drawn 7 is classified as 7
# and the reply to "What is the capital of France?" names Paris. The app's log lines go to OUT_DIR/sample-app.txt.
# SAMPLE_EXPECT_KERNEL_COMPILER=1 (the Vulkan variant with Sharplight.Native.KernelCompiler.Android, #1114): its
# "selftest kernel-compiler" line must say that the APK's libslang-compiler.so loaded and the Vulkan provider must not report the
# compiler missing.
set -uo pipefail
apk="$1"
out="$2"
mkdir -p "$out"
package=dev.sharplight.sample
activity="$package/$package.MainActivity"
files="/sdcard/Android/data/$package/files"
log="$out/sample-app.txt"
fail() { echo "::error title=android-check sample app::$*"; tail -40 "$log" 2>/dev/null; exit 1; }

adb install -r "$apk" || fail "adb install failed"
adb shell am start -W -n "$activity" > /dev/null || fail "the app did not start"
sleep 5
adb shell am force-stop "$package"
for model in ${SAMPLE_ONNX:-} ${SAMPLE_LLM:-}; do
    adb push "$model" "$files/$(basename "$model")" > /dev/null || echo "::warning title=android-check sample app::could not push $(basename "$model"); the app downloads it"
done
adb logcat -c
adb shell am start -W -n "$activity" --ez selftest true > /dev/null || fail "the self-test did not start"

deadline=$((SECONDS + ${SAMPLE_TIMEOUT:-900}))
while (( SECONDS < deadline )); do
    adb logcat -d -v brief -s SharplightSample:* AndroidRuntime:E > "$log"
    if grep -qE 'selftest (done|failed)' "$log"; then
        break
    fi
    if ! adb shell pidof "$package" > /dev/null; then
        sleep 2
        adb logcat -d -v brief -s SharplightSample:* AndroidRuntime:E > "$log"
        grep -qE 'selftest (done|failed)' "$log" || fail "the app exited without a result"
        break
    fi
    sleep 5
done
cat "$log"
grep -q 'selftest failed' "$log" && fail "$(grep -m1 'selftest failed' "$log" | cut -c1-400)"
grep -q 'selftest done' "$log" || fail "no result within ${SAMPLE_TIMEOUT:-900} s"

device=$(grep -m1 'selftest device' "$log" | sed 's/.*selftest device //')
onnx=$(grep -m1 'selftest onnx' "$log" | sed 's/.*selftest onnx //')
llm=$(grep -m1 'selftest llm' "$log" | sed 's/.*selftest llm //')
echo "::notice title=android-check sample app::$device | $onnx | ${llm:0:400}"
[[ "$onnx" == digit=7\ * ]] || fail "mnist-12 did not read the drawn 7: $onnx"
[[ "$llm" == *Paris* ]] || fail "SmolLM2's reply does not name Paris: ${llm:0:400}"
if [[ "${SAMPLE_EXPECT_KERNEL_COMPILER:-0}" == 1 ]]; then
    compiler=$(grep -m1 'selftest kernel-compiler' "$log" | sed 's/.*selftest kernel-compiler //')
    echo "::notice title=android-check sample kernel compiler::${compiler:0:400}"
    [[ "$compiler" == slang=loaded\ * ]] || fail "the APK's libslang-compiler.so did not load: ${compiler:0:400}"
    [[ "$compiler" != *"no kernel compiler"* ]] || fail "the Vulkan provider reports no kernel compiler: ${compiler:0:400}"
fi
