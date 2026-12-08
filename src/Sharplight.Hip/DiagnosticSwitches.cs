using Sharplight.Runtime;

namespace Sharplight.Hip;

/// <summary>
/// Feature toggles (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) of the HIP provider, read once at startup:
/// <list type="bullet">
/// <item><c>SHARPLIGHT_HIP_RUNTIME_DIR=dir</c>: directory with the HIP runtime and hiprtc, searched first (<see cref="HipProviderOptions.RuntimeDirectory"/>).</item>
/// <item><c>SHARPLIGHT_HIP_DUMP_SOURCE=dir</c>: writes the HIP C++ (Slang's CUDA C++ with the HIP prelude) and the code object of every kernel
/// compiled with hiprtc into <c>dir</c>.</item>
/// <item><c>SHARPLIGHT_HIP_FULL_PRELUDE=1</c>: every kernel gets the whole HIP prelude instead of the declarations it reaches
/// (<see cref="HipPreludeIndex"/>; A/B of #2078).</item>
/// </list>
/// The GPUs the provider sees are those the HIP runtime exposes: <c>HIP_VISIBLE_DEVICES</c> / <c>ROCR_VISIBLE_DEVICES</c> select them.
/// </summary>
internal static class DiagnosticSwitches
{
    /// <summary><c>SHARPLIGHT_HIP_DUMP_SOURCE</c>.</summary>
    public static string? DumpSourceDirectory { get; } = FeatureToggles.Read("SHARPLIGHT_HIP_DUMP_SOURCE") is { Length: > 0 } value ? value : null;

    /// <summary><c>SHARPLIGHT_HIP_FULL_PRELUDE</c>.</summary>
    public static bool FullPrelude { get; } = FeatureToggles.ReadBool("SHARPLIGHT_HIP_FULL_PRELUDE") == true;
}
