using Sharplight.Runtime;

namespace Sharplight.Hip;

/// <summary>
/// Feature toggles (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) of the HIP provider, read once at startup:
/// <list type="bullet">
/// <item><c>SHARPLIGHT_HIP_RUNTIME_DIR=dir</c>: directory with the HIP runtime and hiprtc, searched first (<see cref="HipProviderOptions.RuntimeDirectory"/>).</item>
/// <item><c>SHARPLIGHT_HIP_DUMP_SOURCE=dir</c>: writes the HIP C++ (Slang's CUDA C++ with the HIP prelude) and the code object of every kernel
/// compiled with hiprtc into <c>dir</c>.</item>
/// </list>
/// The GPUs the provider sees are those the HIP runtime exposes: <c>HIP_VISIBLE_DEVICES</c> / <c>ROCR_VISIBLE_DEVICES</c> select them.
/// </summary>
internal static class DiagnosticSwitches
{
    /// <summary><c>SHARPLIGHT_HIP_DUMP_SOURCE</c>.</summary>
    public static string? DumpSourceDirectory { get; } = FeatureToggles.Read("SHARPLIGHT_HIP_DUMP_SOURCE") is { Length: > 0 } value ? value : null;
}
