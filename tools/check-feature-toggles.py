#!/usr/bin/env python3
"""Feature toggles are read through Sharplight.Runtime.FeatureToggles, never straight from the environment (#491).

The engine (src/) must not call Environment.GetEnvironmentVariable for a SHARPLIGHT_* switch: FeatureToggles.Read gives the same
environment fallback but lets hosts set the switch from their options objects (DeviceOptions / TaskLoadOptions / SharplightHostingOptions
.FeatureToggles). The files listed in ALLOWED read locations (paths, credentials, endpoints), not feature toggles.

usage: check-feature-toggles.py [root]   (default: the repository root)
"""
import pathlib
import re
import sys

ALLOWED = {
    "src/Sharplight.Core/Runtime/FeatureToggles.cs",  # the registry itself
    "src/Sharplight.Core/Storage/StorageEnvironment.cs",  # storage folders
    "src/Sharplight.Core/Runtime/FileCompilationCache.cs",  # cache folder (DeviceOptions.KernelCacheDirectory)
    "src/Sharplight.Audio/Native/NativeAudioLibrary.cs",  # native library path
    "src/Sharplight.Cuda/Interop/CudaLibraries.cs",  # CUDA library folders
    "src/Sharplight.Vulkan/VulkanLibrary.cs",  # Vulkan loader path
    "src/Sharplight.Video/Ffmpeg/FfmpegLoader.cs",  # FFmpeg folder
    "src/Sharplight.Hub/HubClientOptions.cs",  # credentials / endpoint
    "src/Sharplight.Hub/ModelStore.cs",  # model folder
    "src/Sharplight.Import.HuggingFace/OmniVoiceHfMapping.cs",  # Hugging Face cache folders
    "src/Sharplight.Native/NativeHeapPolicy.cs",  # glibc's own malloc settings (MALLOC_*_THRESHOLD_, GLIBC_TUNABLES)
}

CALL = re.compile(r"Environment\.GetEnvironmentVariable\s*\(")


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
    for failure in failures:
        print(failure)
    if failures:
        print(f"{len(failures)} direct environment read(s); see tools/check-feature-toggles.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
