using System.Globalization;
using Sharplight.Models;

namespace Sharplight.Llm;

/// <summary>
/// Partial sampling settings: the values a model's release recommends (<see cref="FromMetadata"/>: <c>generation_config.json</c> of a Hugging Face
/// checkpoint, the <c>general.sampling.*</c> keys of a GGUF file) or an operator's overrides. A null field leaves the value it is applied
/// <see cref="Over(SamplingOptions)"/> as it is. Servers use them for the fields a request leaves out (#1407).
/// </summary>
public sealed record SamplingDefaults
{
    /// <summary>Softmax temperature, or null.</summary>
    public float? Temperature { get; init; }
    /// <summary>Top-k cut (0 disables), or null.</summary>
    public int? TopK { get; init; }
    /// <summary>Nucleus (top-p) cut (1 disables), or null.</summary>
    public float? TopP { get; init; }
    /// <summary>Min-p cut (0 disables), or null.</summary>
    public float? MinP { get; init; }
    /// <summary>Multiplicative repetition penalty (1 disables), or null.</summary>
    public float? RepetitionPenalty { get; init; }

    /// <summary>True when no field is set.</summary>
    public bool IsEmpty => Temperature is null && TopK is null && TopP is null && MinP is null && RepetitionPenalty is null;

    /// <summary>
    /// What a server samples with when neither the request, the operator nor the model's release names a value: llama.cpp's defaults
    /// (temperature 0.8, top-k 40, top-p 0.95, min-p 0.05). Sampling the whole vocabulary (<see cref="SamplingOptions"/>' own defaults)
    /// lets rare tokens through every few hundred tokens, which garbles tool-call arguments of coding agents that send no sampling fields.
    /// </summary>
    public static SamplingOptions Fallback { get; } = new() { Temperature = 0.8f, TopK = 40, TopP = 0.95f, MinP = 0.05f };

    /// <summary><paramref name="sampling"/> with every field set here replacing its value.</summary>
    /// <param name="sampling">The settings to start from.</param>
    /// <returns>The merged settings.</returns>
    public SamplingOptions Over(SamplingOptions sampling) => sampling with
    {
        Temperature = Temperature ?? sampling.Temperature,
        TopK = TopK ?? sampling.TopK,
        TopP = TopP ?? sampling.TopP,
        MinP = MinP ?? sampling.MinP,
        RepetitionPenalty = RepetitionPenalty ?? sampling.RepetitionPenalty,
    };

    /// <summary>These values with every unset field taken from <paramref name="fallback"/>.</summary>
    /// <param name="fallback">The values to fall back to, or null.</param>
    /// <returns>The merged values.</returns>
    public SamplingDefaults Over(SamplingDefaults? fallback) => fallback is null ? this : new SamplingDefaults
    {
        Temperature = Temperature ?? fallback.Temperature,
        TopK = TopK ?? fallback.TopK,
        TopP = TopP ?? fallback.TopP,
        MinP = MinP ?? fallback.MinP,
        RepetitionPenalty = RepetitionPenalty ?? fallback.RepetitionPenalty,
    };

    /// <summary>
    /// The recommended sampling of a model from its canonical metadata (<see cref="CanonicalKeys.SamplingTemperature"/>, <see cref="CanonicalKeys.SamplingTopK"/>,
    /// <see cref="CanonicalKeys.SamplingTopP"/>, <see cref="CanonicalKeys.SamplingMinP"/>, <see cref="CanonicalKeys.SamplingRepetitionPenalty"/>), or null when it names none.
    /// Values out of range are ignored.
    /// </summary>
    /// <param name="metadata">The model's canonical metadata.</param>
    /// <returns>The recommended values, or null.</returns>
    public static SamplingDefaults? FromMetadata(IReadOnlyDictionary<string, object> metadata)
    {
        float? Float(string key) => metadata.TryGetValue(key, out var value) && ToDouble(value) is { } v && double.IsFinite(v) ? (float)v : null;
        var defaults = new SamplingDefaults
        {
            Temperature = Float(CanonicalKeys.SamplingTemperature) is { } t and >= 0 ? t : null,
            TopK = Float(CanonicalKeys.SamplingTopK) is { } k and >= 0 and <= int.MaxValue ? (int)k : null,
            TopP = Float(CanonicalKeys.SamplingTopP) is { } p and > 0 and <= 1 ? p : null,
            MinP = Float(CanonicalKeys.SamplingMinP) is { } m and >= 0 and < 1 ? m : null,
            RepetitionPenalty = Float(CanonicalKeys.SamplingRepetitionPenalty) is { } r and > 0 ? r : null,
        };
        return defaults.IsEmpty ? null : defaults;
    }

    private static double? ToDouble(object value) => value switch
    {
        string => null,
        bool => null,
        IConvertible c => c.ToDouble(CultureInfo.InvariantCulture),
        _ => null,
    };
}
