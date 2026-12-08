#!/usr/bin/env python3
"""Feature toggles are read through Sharplight.Runtime.FeatureToggles, never straight from the environment (#491).

The engine (src/) must not call Environment.GetEnvironmentVariable for a SHARPLIGHT_* switch: FeatureToggles.Read gives the same
environment fallback but lets hosts set the switch from code (FeatureToggles.Set, SharplightHostingOptions.FeatureToggles). The files listed in ALLOWED read locations (paths, credentials, endpoints), not feature toggles.

Numbers parse with FeatureToggles.ReadInt / ReadLong / ReadDouble (#1121): int.Parse / long.Parse / double.Parse (or TryParse) on a
toggle value throws on a malformed value or depends on the culture, so the check flags them too (a parse of the read value, or of the
variable a `Read(...) is { } v ?` pattern binds). Lists such as "1,2,3" (Read(...)?.Split(',')) are text-valued switches and stay.

usage: check-feature-toggles.py [root]   (default: the repository root)
"""
import pathlib
import re
import sys

ALLOWED = {
    "src/Sharplight.Core/Runtime/FeatureToggles.cs",  # the registry itself
    "src/Sharplight.Core/Storage/StorageEnvironment.cs",  # storage folders
    # native library locations: the fallback of a provider / package option (#1091), read where the static loader resolves
    "src/Sharplight.Audio/Native/NativeAudioLibrary.cs",  # NativeAudioDeviceOptions.LibraryPath
    "src/Sharplight.Bashkit/BashkitLibrary.cs",  # BashkitLibrary.Path (BASHKIT_LIBRARY; the package does not reference Core, #2258)
    "src/Sharplight.Cuda/Interop/CudaLibraries.cs",  # CudaProviderOptions.RuntimeDirectory / BlasDirectory
    "src/Sharplight.Hip/Interop/HipLibraries.cs",  # HipProviderOptions.RuntimeDirectory, ROCM_PATH / HIP_PATH (#2065)
    "src/Sharplight.Video/Ffmpeg/FfmpegLoader.cs",  # SharplightVideoOptions.FfmpegDirectory
    "src/Sharplight.Hub/HubClientOptions.cs",  # credentials / endpoint
    "src/Sharplight.Hub/ModelStore.cs",  # model folder
    "src/Sharplight.Import.HuggingFace/OmniVoiceHfMapping.cs",  # Hugging Face cache folders
    "src/Sharplight.Metal/MetalToolchain.cs",  # Apple's DEVELOPER_DIR (Xcode location), only checked for being set (#1235)
    "src/Sharplight.Native/NativeHeapPolicy.cs",  # glibc's own malloc settings (MALLOC_*_THRESHOLD_, GLIBC_TUNABLES)
    "src/Sharplight.Native/NativeLibraries.cs",  # SHARPLIGHT_CUDA_RUNTIME_DIR only checked for being set: it wins over NVRTC next to the library (#1120)
}

CALL = re.compile(r"Environment\.GetEnvironmentVariable\s*\(")
PARSE = re.compile(
    r"\b(?:int|long|double)\.(?:Try)?Parse\(\s*(?:\w+\.)*Read\("  # int.Parse(Read("SHARPLIGHT_X") ...)
    r"|\bRead\(\s*\"SHARPLIGHT_\w+\"\s*\)\s+is\s+\{[^}]*\}\s+(\w+)\s*\?\s*(?:int|long|double)\.Parse\(\s*\1\b"  # Read(..) is { } v ? int.Parse(v ..)
)


def main() -> int:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent)
    failures = []
    for path in sorted((root / "src").rglob("*.cs")):
        rel = path.relative_to(root).as_posix()
        if "/obj/" in rel or "/bin/" in rel or rel in ALLOWED:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if CALL.search(line) and not line.lstrip().startswith("//"):
                failures.append(f"{rel}:{number}: read feature toggles with FeatureToggles.Read, not Environment.GetEnvironmentVariable")
            if PARSE.search(line) and not line.lstrip().startswith("//"):
                failures.append(f"{rel}:{number}: parse numeric toggles with FeatureToggles.ReadInt / ReadLong / ReadDouble, not int.Parse")
    for failure in failures:
        print(failure)
    if failures:
        print(f"{len(failures)} direct environment read(s) or hand-parsed toggle(s); see tools/check-feature-toggles.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
