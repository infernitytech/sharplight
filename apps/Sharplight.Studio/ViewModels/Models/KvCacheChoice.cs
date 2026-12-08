using Sharplight.Studio.Models;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A KV cache element type choice.</summary>
/// <param name="Value">The engine's name.</param>
/// <param name="Name">Shown in the picker.</param>
internal sealed record KvCacheChoice(string Value, string Name)
{
    /// <summary>The choices.</summary>
    public static IReadOnlyList<KvCacheChoice> All { get; } =
    [
        new(LoadSettings.AutoKvCacheType, "Auto (model's default: FP8 if the checkpoint declares it, else F16)"),
        new("f16", "F16"),
        new("q8_0", "Q8_0 (half the memory)"),
        new("f8e4m3_b32", "FP8 (E4M3, about half the memory of f16)"),
        new("f8e4m3", "FP8 per-tensor (E4M3 without scales, as vLLM; half the memory of f16)"),
        new("q4_0", "Q4_0 (quarter, less accurate)"),
        new("f32", "F32"),
    ];

    /// <summary>The choice of a stored KV cache type: Auto for none (null, empty or <c>auto</c>), else the matching type, else Auto.</summary>
    /// <param name="value">The settings' KV cache type.</param>
    public static KvCacheChoice For(string? value)
        => string.IsNullOrEmpty(value) ? All[0] : All.FirstOrDefault(choice => string.Equals(choice.Value, value, StringComparison.OrdinalIgnoreCase)) ?? All[0];
}
