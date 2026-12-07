using System.Text.RegularExpressions;
using Sharplight.Hub.Catalog;
using Sharplight.Package;
using Sharplight.Tensors;

namespace Sharplight.FeedTool;

/// <summary>
/// One package to build: a feed model's variant resolved against the verified catalog (<see cref="FeedDefinition"/>). The package id is
/// <c>&lt;model&gt;.&lt;variant&gt;</c>; the source is converted as the catalog installs it and, with <see cref="Quantize"/>, re-quantized
/// by the engine's requantizer (llama-quantize's mix rules).
/// </summary>
internal sealed partial record FeedBuildPlan
{
    /// <summary>Model id (the package group).</summary>
    public required string ModelId { get; init; }

    /// <summary>Variant id within the model.</summary>
    public required string VariantId { get; init; }

    /// <summary>Model name shared by every variant.</summary>
    public required string ModelName { get; init; }

    /// <summary>The catalog variant (with companions) the package is converted from.</summary>
    public required CatalogInstallPlan Source { get; init; }

    /// <summary>The mix applied after conversion, or <see langword="null"/> for the source's own weights.</summary>
    public QuantizationMix? Quantize { get; init; }

    /// <summary>Whether the <see cref="Quantize"/> pass uses an importance matrix computed from the calibration text (<see cref="FeedVariantDefinition.Calibrate"/>).</summary>
    public bool Calibrate { get; init; }

    /// <summary>
    /// The note of the passed comparison of the <see cref="Quantize"/>d weights with the source (<see cref="FeedVariantDefinition.Verified"/>),
    /// or <see langword="null"/> when they were not compared.
    /// </summary>
    public string? Verified { get; init; }

    /// <summary>Variant label.</summary>
    public required string Label { get; init; }

    /// <summary>Weight quantization of the package (<c>Q4_K_M</c>, <c>BF16</c>, <c>FP8</c>).</summary>
    public string? Quantization { get; init; }

    /// <summary>Quality tier relative to <see cref="Reference"/>, or <see langword="null"/>.</summary>
    public string? Quality { get; init; }

    /// <summary>Quality note, or <see langword="null"/>.</summary>
    public string? QualityNote { get; init; }

    /// <summary>The variant hosts offer first.</summary>
    public bool Recommended { get; init; }

    /// <summary>The precision quality tiers refer to.</summary>
    public string? Reference { get; init; }

    /// <summary>The package id: <c>&lt;model&gt;.&lt;variant&gt;</c>.</summary>
    public string PackageId => $"{ModelId}.{VariantId}";

    /// <summary>Identifies the converted source: plans with the same key share one download and conversion.</summary>
    public string SourceKey => Source.Key;

    /// <summary>The catalog entry of the source.</summary>
    public CatalogEntry Entry => Source.Entry;

    /// <summary>The catalog variant of the source.</summary>
    public CatalogVariant Variant => Source.Variant;

    /// <summary>The quality tier of a mix (by the bits of its main type): 8-bit near-lossless, 5-6 bit high, 4 bit good, 3 bit reduced, below low.</summary>
    /// <param name="mix">The mix.</param>
    /// <returns>The tier.</returns>
    public static string QualityOf(QuantizationMix mix)
    {
        ArgumentNullException.ThrowIfNull(mix);
        if (mix.Type == DataType.Q8_0)
        {
            return "near-lossless";
        }

        return mix.Name.ToUpperInvariant() switch
        {
            var name when name.StartsWith("Q6", StringComparison.Ordinal) || name.StartsWith("Q5", StringComparison.Ordinal) => "high",
            var name when name.StartsWith("Q4", StringComparison.Ordinal) || name.StartsWith("IQ4", StringComparison.Ordinal) => "good",
            var name when name.StartsWith("Q3", StringComparison.Ordinal) || name.StartsWith("IQ3", StringComparison.Ordinal) => "reduced",
            _ => "low",
        };
    }

    /// <summary>
    /// The quantization options for <see cref="Quantize"/>. Multimodal towers (<c>vision.*</c>, <c>audio.*</c>) keep the source type (#2136): llama.cpp
    /// ships them as a separate BF16 / F16 mmproj that llama-quantize never touches, and the towers are verified at that precision.
    /// </summary>
    /// <param name="importance">The importance matrix by canonical weight name (with <see cref="Calibrate"/>), or <see langword="null"/>.</param>
    /// <returns>The options (the CPU requantizer).</returns>
    /// <exception cref="InvalidOperationException">The plan has no mix, or it calibrates and <paramref name="importance"/> is missing.</exception>
    public PackageQuantizeOptions QuantizeOptions(IReadOnlyDictionary<string, float[]>? importance = null)
    {
        var mix = Quantize ?? throw new InvalidOperationException($"{PackageId} is not quantized by Sharplight.");
        if (Calibrate && importance is null)
        {
            throw new InvalidOperationException($"{PackageId} is quantized with an importance matrix; calibrate first.");
        }

        var options = new PackageQuantizeOptions { Type = mix.Type, Mix = mix, Importance = importance, Requantizer = Sharplight.Cpu.CpuWeightRequantizer.Instance };
        options.Overrides.Add((TowerWeights(), null));
        return options;
    }

    [GeneratedRegex(@"^(vision|audio)\.")]
    private static partial Regex TowerWeights();
}
