#!/usr/bin/env bash
# Publishes the C API library (src/Sharplight.Native) with NativeAOT, fails on any trim/AOT warning (IL2xxx/IL3xxx), builds smoke.c
# against its header and runs it. The host executable lies in another folder than the library, and the environment points Sharplight
# at folders the engine must not touch. See docs/c-api.md.
#
#   RID=linux-x64 (default) | osx-arm64 | win-x64   the target, on its own OS (Windows: Git Bash with LLVM's clang and llvm-readobj)
#   C_API_LIB=<folder>                               test this library folder (a release archive's lib/, next to its include/) instead of
#                                                    publishing; C_API_INCLUDE=<folder> overrides the header's folder
#   SHARPLIGHT_SMOKE_MODEL=<small GGUF chat model>   also prepare, load, cancel, chat and unload it, once per device of
#   SHARPLIGHT_SMOKE_DEVICES="cpu vulkan"            (or SHARPLIGHT_SMOKE_DEVICE=<one>; default auto; linux-x64 / win-x64 also cuda, #1120)
#   SHARPLIGHT_SMOKE_SPEECH_MODEL=<speech GGUF>      with SHARPLIGHT_SMOKE_SPEECH_WAV=<16-bit or float WAV>: live transcriptions (#959)
#                                                    on SHARPLIGHT_SMOKE_SPEECH_DEVICE (default auto); SHARPLIGHT_SMOKE_SPEECH_EXPECT=<word> must be in the transcript,
#                                                    SHARPLIGHT_SMOKE_SPEECH_PACE=1 pushes in real time (0.5 = twice as fast)
#   SHARPLIGHT_SMOKE_EMBED_MODEL=<model>             task models (#1485) on SHARPLIGHT_SMOKE_TASK_DEVICE (default auto): embeddings ("text-embedding"),
#   SHARPLIGHT_SMOKE_RERANK_MODEL=<model>            reranking, text classification and speech synthesis (SHARPLIGHT_SMOKE_TTS_PROJECTOR: its
#   SHARPLIGHT_SMOKE_CLASSIFY_MODEL=<model>          projector, e.g. Qwen3-TTS's gen mmproj; SHARPLIGHT_SMOKE_TTS_VOICE: a voice name)
#   SHARPLIGHT_SMOKE_TTS_MODEL=<model>
#   SHARPLIGHT_SMOKE_IMAGE_CLASSIFY_MODEL=<model>    vision models (#1487) on SHARPLIGHT_SMOKE_TASK_DEVICE, run on SHARPLIGHT_SMOKE_VISION_IMAGE (PPM;
#   SHARPLIGHT_SMOKE_IMAGE_EMBED_MODEL=<model>       default a synthetic picture): image classification, image embedding, object detection,
#   SHARPLIGHT_SMOKE_DETECT_MODEL=<model>            depth, promptable / semantic segmentation, OCR (SHARPLIGHT_SMOKE_OCR_EXPECT=<text>
#   SHARPLIGHT_SMOKE_DEPTH_MODEL=<model>             must be in its text) and upscaling
#   SHARPLIGHT_SMOKE_SEGMENT_MODEL=<model>  SHARPLIGHT_SMOKE_SEMANTIC_MODEL=<model>  SHARPLIGHT_SMOKE_OCR_MODEL=<model>  SHARPLIGHT_SMOKE_UPSCALE_MODEL=<model>
#   SHARPLIGHT_SMOKE_VL_MODEL=<GGUF> SHARPLIGHT_SMOKE_VL_PROJECTOR=<mmproj> SHARPLIGHT_SMOKE_IMAGE=<PNG/JPEG>   image parts in chat
#                                                    messages (#1492, on SHARPLIGHT_SMOKE_TASK_DEVICE; tiny-random-gemma3-vl is enough)
#   SHARPLIGHT_SMOKE_OMNI_MODEL=<GGUF/.slm> [SHARPLIGHT_SMOKE_OMNI_PROJECTOR=<audio mmproj>] SHARPLIGHT_SMOKE_OMNI_WAV=<WAV>   audio parts
#                                                    (WAV bytes and decoded samples; tiny-random-qwen2_5-omni converted to .slm is enough);
#                                                    SHARPLIGHT_SMOKE_OMNI_VIDEO=1 also sends a video part of synthetic frames (#1500)
#   SHARPLIGHT_SMOKE_S2S_MODEL=<model> SHARPLIGHT_SMOKE_S2S_WAV=<WAV>   speech conversations (#1500) on a "speech-to-speech" model
#                                                    (Moshi; tiny-moshi converted to .slm is enough), on SHARPLIGHT_SMOKE_TASK_DEVICE
#   SHARPLIGHT_SMOKE_SPEAKING_MODEL=<model> [SHARPLIGHT_SMOKE_SPEAKING_PROJECTOR=<mmproj>]   a chat model with its own voice (#1500):
#                                                    spoken answers (on_audio), and with SHARPLIGHT_SMOKE_S2S_WAV a conversation on it
#   SHARPLIGHT_SMOKE_COLBERT_MODEL=<model>           text and retrieval task models (#1490), same device: multi-vector ("multi-vector-embedding"),
#   SHARPLIGHT_SMOKE_SPLADE_MODEL=<model>            sparse ("sparse-embedding"), zero-shot (an NLI model), token classification (NER),
#   SHARPLIGHT_SMOKE_ZERO_SHOT_MODEL=<model>         entity extraction (GLiNER; SHARPLIGHT_SMOKE_GLINER_TINY=1 for random weights), span
#   SHARPLIGHT_SMOKE_NER_MODEL=<model>               scoring (a decision model) and time series forecasting
#   SHARPLIGHT_SMOKE_GLINER_MODEL=<model>
#   SHARPLIGHT_SMOKE_DECISION_MODEL=<model>          (and typed decisions, #1497)
#   SHARPLIGHT_SMOKE_DECISION_IMAGE_MODEL=<model>    a decision model with a vision tower (Clef-Flash; tiny-random-clef-vl converted to .slm):
#                                                    span scoring and decisions with images (#1497)
#   SHARPLIGHT_SMOKE_FORECAST_MODEL=<model>
#   SHARPLIGHT_SMOKE_IMAGE_MODEL=<model>             generation models (#1488) on SHARPLIGHT_SMOKE_GENERATION_DEVICE (default auto): image
#   SHARPLIGHT_SMOKE_VIDEO_MODEL=<model>             generation (tiny FLUX / SD as .slm), video generation, video enhancement,
#   SHARPLIGHT_SMOKE_ENHANCE_MODEL=<model>           3D generation (from a synthetic photo); each checks progress, previews and
#   SHARPLIGHT_SMOKE_MESH_MODEL=<model>              cancellation
#   SHARPLIGHT_SMOKE_VAD_MODEL=<model>               audio task models (#1489), same device: voice activity, audio embedding / zero-shot
#   SHARPLIGHT_SMOKE_AUDIO_EMBED_MODEL=<model>       classification, source separation and codec encode / decode on
#   SHARPLIGHT_SMOKE_SEPARATION_MODEL=<model>        SHARPLIGHT_SMOKE_AUDIO_WAV (else SHARPLIGHT_SMOKE_SPEECH_WAV, else a tone); music and
#   SHARPLIGHT_SMOKE_CODEC_MODEL=<model>             audio generation with progress (and preview audio for music)
#   SHARPLIGHT_SMOKE_MUSIC_MODEL=<model>
#   SHARPLIGHT_SMOKE_LANGUAGE_ID_MODEL=<model>       spoken-language identification (#2872) on the same audio (a SpeechBrain VoxLingua107 folder)
#   SHARPLIGHT_SMOKE_AUDIO_GENERATION_MODEL=<model>
#   SHARPLIGHT_SMOKE_SMAPS=<prefix>                  Linux: /proc/self/smaps at each step, <prefix>-{before,prepared,...}.txt (#681);
#                                                    macOS: footprint parts, malloc zones and dirty pages per VM region tag (#809)
#   SHARPLIGHT_SMOKE_SETTLE_MS=<ms>                  measure the unloaded process again after that long (Metal frees GPU memory later)
#   SHARPLIGHT_SMOKE_IDLE_MS=<ms>                    measure the process 2 s and <ms> after the first prepare, or with NO_PREPARE after the
#                                                    load (idle compile workers release their Slang global sessions after
#                                                    SHARPLIGHT_COMPILE_IDLE_MS, #640 / #672; passed through)
#   MallocSpaceEfficient=1                           macOS: let malloc return freed memory (docs/c-api.md, #809; passed through)
#   SHARPLIGHT_SMOKE_CONTEXT=8192 SHARPLIGHT_SMOKE_KV_TOKENS=8192   the model's context / KV pool (default 512 / 1024; 2 slots, q8_0)
#   SHARPLIGHT_SMOKE_NO_PREPARE=1                    skip the prepares that complete: the load compiles (cold load time, #684)
#   AOT_CODESIGN=<entitlements.plist>|none           macOS: sign the library and the host with the hardened runtime (codesign.sh) first
#   RID=linux-bionic-arm64|linux-bionic-x64          Android (#708): CC = the NDK's clang for the target (e.g.
#                                                    aarch64-linux-android24-clang), C_API_EXEC = the command that runs Android programs
#                                                    here (tools/android-check/bionic-run.sh); the library has no Slang next to it
#   C_API_HOST=<smoke executable>                    use this build of smoke.c instead of compiling it (a runner without the compiler:
#                                                    the NDK has no arm64 Linux host tools)
#
# Linux needs gcc (CC), clang (or CPP_LINKER=gcc) and zlib; macOS and Windows clang (CC).
# Plan-fit and a failing load run on a GGUF header fixture of the repository.
set -euo pipefail
cd "$(dirname "$0")/../.."
# Every out parameter of the header states its ownership (#1518).
python3 tools/c-api-check/check-ownership.py
source tools/aot-check/publish.sh
rid="${RID:-linux-x64}"
# nvrtc: the CUDA runtime compiler next to the library (linux-x64 / win-x64 only, #1120); cpu_native: the native CPU kernel library
# (SME / AMX, #2390), checked when the publish has it.
nvrtc=''
cpu_native=''
case "$rid" in
    linux-bionic-*) library=libSharplight.Native.so slang='' host=smoke ;;
    linux-x64) library=libSharplight.Native.so slang=libslang-compiler.so nvrtc=libnvrtc.so.13 cpu_native=libsharplight_cpu.so host=smoke ;;
    linux-*) library=libSharplight.Native.so slang=libslang-compiler.so host=smoke ;;
    osx-*) library=libSharplight.Native.dylib slang=libslang-compiler.dylib cpu_native=libsharplight_cpu.dylib host=smoke ;;
    win-x64) library=Sharplight.Native.dll slang=slang-compiler.dll nvrtc=nvrtc64_130_0.dll host=smoke.exe ;;
    win-*) library=Sharplight.Native.dll slang=slang-compiler.dll host=smoke.exe ;;
    *) echo "c-api-check: unknown RID $rid" >&2; exit 1 ;;
esac
# Paths handed to native programs: Windows ones on Windows (Git Bash converts only some arguments).
native_path() {
    if [[ "$rid" == win-* ]]; then cygpath -m "$1"; else echo "$1"; fi
}

out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
if [[ -n "${C_API_LIB:-}" ]]; then
    # A copy: signing changes the files.
    mkdir "$out/lib"
    cp -R "$C_API_LIB/." "$out/lib/"
    include="$(cd "${C_API_INCLUDE:-$C_API_LIB/../include}" && pwd)"
else
    AOT_CODESIGN='' publish_aot src/Sharplight.Native "$out/lib"
    include="$out/lib/include"
fi
lib="$out/lib"
[[ -f "$lib/$library" ]] || { echo "c-api-check: $lib has no $library" >&2; exit 1; }
[[ -z "$slang" || -f "$lib/$slang" ]] || { echo "c-api-check: $lib has no $slang" >&2; exit 1; }
[[ -z "$nvrtc" || -f "$lib/$nvrtc" ]] || { echo "c-api-check: $lib has no $nvrtc" >&2; exit 1; }
# A prefix that runs the host (Android: tools/android-check/bionic-run.sh), word-split.
read -r -a exec_prefix <<< "${C_API_EXEC:-}"
# A prebuilt Android host (C_API_HOST) has no RUNPATH to this folder: bionic's linker takes LD_LIBRARY_PATH.
library_path=()
if [[ "$rid" == linux-bionic-* ]]; then library_path=("LD_LIBRARY_PATH=$lib"); fi
mkdir "$out/host" "$out/home"

warnings=(-std=c11 -Wall -Wextra -Werror)
if [[ -n "${C_API_HOST:-}" ]]; then
    cp "$C_API_HOST" "$out/host/$host"
    chmod +x "$out/host/$host"
else
case "$rid" in
    linux-bionic-*)
        # Against the SONAME (-l): bionic's linker matches the exports' version V1.0 by it.
        [[ -n "${CC:-}" ]] || { echo "c-api-check: set CC to the NDK's clang for $rid" >&2; exit 1; }
        "$CC" "${warnings[@]}" -pedantic -I"$include" tools/c-api-check/smoke.c -o "$out/host/$host" -L"$lib" -lSharplight.Native \
            -Wl,-rpath,"$lib" -lm ;;
    linux-*)
        "${CC:-gcc}" "${warnings[@]}" -pedantic -I"$include" tools/c-api-check/smoke.c -o "$out/host/$host" "$lib/$library" \
            -Wl,-rpath,"$lib" -pthread -lm ;;
    osx-*)
        "${CC:-clang}" "${warnings[@]}" -I"$include" tools/c-api-check/smoke.c -o "$out/host/$host" -L"$lib" -lSharplight.Native \
            -Wl,-rpath,"$lib" ;;
    win-*)
        # Against the import library; the DLL is found through PATH, Slang next to it through the library's own folder.
        "${CC:-clang}" "${warnings[@]}" -D_CRT_SECURE_NO_WARNINGS -I"$(native_path "$include")" tools/c-api-check/smoke.c \
            -o "$(native_path "$out/host/$host")" "$(native_path "$lib/Sharplight.Native.lib")" -lshell32 ;;
esac
fi

if [[ "$rid" == osx-* && -n "${AOT_CODESIGN:-}" ]]; then
    entitlements=()
    if [[ "$AOT_CODESIGN" != none ]]; then entitlements=("$AOT_CODESIGN"); fi
    tools/aot-check/codesign.sh "$lib" ${entitlements[@]+"${entitlements[@]}"}
    tools/aot-check/codesign.sh "$out/host" ${entitlements[@]+"${entitlements[@]}"}
fi

header="$(realpath tests/Sharplight.Import.Gguf.Tests/Fixtures/Llama-3.2-1B-Instruct-Q4_0_4_4.header.gguf)"
model_args=()
if [[ -n "${SHARPLIGHT_SMOKE_MODEL:-}" ]]; then model_args=("$(native_path "$(realpath "$SHARPLIGHT_SMOKE_MODEL")")"); fi
# Vision models (#1487) and the test image: absolute paths as well (the host runs in another folder).
for vision in SHARPLIGHT_SMOKE_VISION_IMAGE SHARPLIGHT_SMOKE_IMAGE_CLASSIFY_MODEL SHARPLIGHT_SMOKE_IMAGE_EMBED_MODEL SHARPLIGHT_SMOKE_DETECT_MODEL \
    SHARPLIGHT_SMOKE_DEPTH_MODEL SHARPLIGHT_SMOKE_SEGMENT_MODEL SHARPLIGHT_SMOKE_SEMANTIC_MODEL SHARPLIGHT_SMOKE_OCR_MODEL SHARPLIGHT_SMOKE_UPSCALE_MODEL; do
    if [[ -n "${!vision:-}" ]]; then export "$vision=$(native_path "$(realpath "${!vision}")")"; fi
done
# The host runs in another folder: absolute paths.
for speech in SHARPLIGHT_SMOKE_SPEECH_MODEL SHARPLIGHT_SMOKE_SPEECH_WAV SHARPLIGHT_SMOKE_EMBED_MODEL SHARPLIGHT_SMOKE_RERANK_MODEL \
    SHARPLIGHT_SMOKE_CLASSIFY_MODEL SHARPLIGHT_SMOKE_TTS_MODEL SHARPLIGHT_SMOKE_TTS_PROJECTOR SHARPLIGHT_SMOKE_COLBERT_MODEL \
    SHARPLIGHT_SMOKE_SPLADE_MODEL SHARPLIGHT_SMOKE_ZERO_SHOT_MODEL SHARPLIGHT_SMOKE_NER_MODEL SHARPLIGHT_SMOKE_GLINER_MODEL \
    SHARPLIGHT_SMOKE_DECISION_MODEL SHARPLIGHT_SMOKE_DECISION_IMAGE_MODEL SHARPLIGHT_SMOKE_FORECAST_MODEL SHARPLIGHT_SMOKE_VAD_MODEL \
    SHARPLIGHT_SMOKE_AUDIO_EMBED_MODEL SHARPLIGHT_SMOKE_SEPARATION_MODEL SHARPLIGHT_SMOKE_CODEC_MODEL SHARPLIGHT_SMOKE_MUSIC_MODEL \
    SHARPLIGHT_SMOKE_AUDIO_GENERATION_MODEL SHARPLIGHT_SMOKE_LANGUAGE_ID_MODEL SHARPLIGHT_SMOKE_AUDIO_WAV; do
    if [[ -n "${!speech:-}" ]]; then export "$speech=$(native_path "$(realpath "${!speech}")")"; fi
done
for generation in SHARPLIGHT_SMOKE_IMAGE_MODEL SHARPLIGHT_SMOKE_VIDEO_MODEL SHARPLIGHT_SMOKE_ENHANCE_MODEL SHARPLIGHT_SMOKE_MESH_MODEL; do
    if [[ -n "${!generation:-}" ]]; then export "$generation=$(native_path "$(realpath "${!generation}")")"; fi
done
for conversation in SHARPLIGHT_SMOKE_S2S_MODEL SHARPLIGHT_SMOKE_S2S_WAV SHARPLIGHT_SMOKE_SPEAKING_MODEL SHARPLIGHT_SMOKE_SPEAKING_PROJECTOR; do
    if [[ -n "${!conversation:-}" ]]; then export "$conversation=$(native_path "$(realpath "${!conversation}")")"; fi
done
read -r -a devices <<< "${SHARPLIGHT_SMOKE_DEVICES:-${SHARPLIGHT_SMOKE_DEVICE:-}}"
if [[ ${#devices[@]} -eq 0 ]]; then devices=(""); fi

run=0
for device in "${devices[@]}"; do
    run=$((run + 1))
    device_args=()
    if [[ ${#model_args[@]} -gt 0 && -n "$device" ]]; then device_args=("$device"); fi
    echo "c-api-check: run $run (${model_args[*]:-no model}${device:+ on $device})"
    # Every place the engine could fall back to without an explicit storage root points into $out, and must stay untouched.
    (cd "$out/host" && env -u XDG_CONFIG_HOME -u XDG_CACHE_HOME -u XDG_DATA_HOME HOME="$out/home" USERPROFILE="$(native_path "$out/home")" \
        LOCALAPPDATA="$(native_path "$out/home/AppData/Local")" APPDATA="$(native_path "$out/home/AppData/Roaming")" \
        SHARPLIGHT_HOME="$(native_path "$out/env-home")" SHARPLIGHT_COMPILATION_CACHE="$(native_path "$out/env-cache")" \
        PATH="$lib:$PATH" ${library_path[@]+"${library_path[@]}"} \
        ${exec_prefix[@]+"${exec_prefix[@]}"} "./$host" "$(native_path "$out/störage-$run")" "$(native_path "$header")" ${model_args[@]+"${model_args[@]}"} ${device_args[@]+"${device_args[@]}"} \
        > "$out/stdout.txt" 2> "$out/stderr.txt") || { cat "$out/stdout.txt"; cat "$out/stderr.txt" >&2; exit 1; }
    cat "$out/stdout.txt"
    # Drivers may write to stderr on their own (docs/c-api.md); the engine must not.
    grep -vE '^WARNING: lavapipe is not a conformant vulkan implementation' "$out/stderr.txt" > "$out/stderr-engine.txt" || true
    if [[ -s "$out/stderr-engine.txt" ]]; then
        echo "c-api-check: something wrote to stderr:" >&2
        cat "$out/stderr-engine.txt" >&2
        exit 1
    fi
    # The library found its own folder (dladdr / GetModuleHandleExW) and Slang next to it, though the host lies elsewhere.
    if [[ -n "$slang" ]]; then
        grep -q 'Sharplight library folder: .*; Slang next to it: yes' "$out/stdout.txt" \
            || { echo "c-api-check: the library did not find Slang next to itself" >&2; exit 1; }
    else
        grep -q 'Sharplight library folder: .*; Slang next to it: no' "$out/stdout.txt" \
            || { echo "c-api-check: the library did not report its folder" >&2; exit 1; }
    fi
    if [[ -n "$nvrtc" ]]; then
        grep -q 'Sharplight library folder: .*; NVRTC next to it: yes' "$out/stdout.txt" \
            || { echo "c-api-check: the library did not find NVRTC next to itself" >&2; exit 1; }
    fi
    # The native CPU kernel library (SME / AMX, #2390): when the package ships it beside the library (PublishCpuNativeFlat*), the CPU
    # device must have loaded it from there, though the host lies elsewhere (#2395).
    if [[ -n "$cpu_native" && -f "$lib/$cpu_native" ]]; then
        grep -qx 'native CPU library: loaded' "$out/stdout.txt" \
            || { echo "c-api-check: $cpu_native ships next to the library but the CPU device did not load it: $(grep '^native CPU library: ' "$out/stdout.txt" || echo 'no native_cpu_library capability')" >&2; exit 1; }
        echo "c-api-check: $cpu_native loaded"
    fi
done

for untouched in "$out/env-home" "$out/env-cache"; do
    if [[ -e "$untouched" ]]; then
        echo "c-api-check: the engine wrote to $untouched" >&2
        exit 1
    fi
done
if found="$(find "$out/home" -iname '*sharplight*' | head -1)" && [[ -n "$found" ]]; then
    echo "c-api-check: the engine wrote to $found" >&2
    exit 1
fi

# The exports are exactly the functions of the header.
case "$rid" in
    linux-*) exports="$("${NM:-nm}" -D --defined-only "$lib/$library" | awk '{sub(/@.*/, "", $3); print $3}')" ;;
    osx-*) exports="$(nm -gU "$lib/$library" | awk '{print $3}' | sed 's/^_//')" ;;
    win-*)
        if command -v llvm-readobj > /dev/null; then
            exports="$(llvm-readobj --coff-exports "$lib/$library" | awk '/Name:/ {print $2}')"
        else
            exports="$(objdump -p "$lib/$library" | grep -oE '\bsharplight_[a-z_]+$')"
        fi ;;
esac
# Without the header's static inline helpers (sharplight_device_at, ...), which are not exported (no \b: BSD sed lacks it).
inline_helpers="$(sed -nE 's/^static inline .*[^a-z_](sharplight_[a-z_]+)\(.*/\1/p' "$include/sharplight.h")"
diff <(grep -oE '\bsharplight_[a-z_]+\(' "$include/sharplight.h" | tr -d '(' | sort -u | grep -vxF -e "$inline_helpers") \
    <(echo "$exports" | grep '^sharplight_' | sort -u)
echo "c-api-check: passed ($rid, $run run(s))"
