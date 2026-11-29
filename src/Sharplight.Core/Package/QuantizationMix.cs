using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// A llama.cpp-style quantization mix (<c>llama-quantize</c>'s file types such as <c>Q4_K_M</c>): a base type for every product weight and
/// embedding table, with llama.cpp's per-weight rules (<c>llama_tensor_get_type</c>) on top — the output head (and a tied embedding table)
/// at q6_k, <c>attention.v</c> and <c>mlp.down</c> at higher precision in some layers, and so on. The rules read the package's canonical
/// weight names (<c>layers.N.attention.v.weight</c>, <c>layers.N.mlp.down.weight</c>, <c>lm_head.weight</c>, ...), so a package converted
/// from a GGUF gets the types <c>llama-quantize</c> gives that GGUF. Architecture-specific rules of llama.cpp (Falcon, 70B models, eight
/// experts) are applied from the package's shapes and source metadata; rules for architectures llama.cpp special-cases by name beyond
/// those (GLM-5-Next, Raon-1, Muse Spark) are not.
/// </summary>
public sealed class QuantizationMix
{
    private QuantizationMix(string name, DataType type, QuantizationMixKind kind)
    {
        Name = name;
        Type = type;
        Kind = kind;
    }

    /// <summary>llama.cpp's name of the mix, e.g. <c>Q4_K_M</c>.</summary>
    public string Name { get; }

    /// <summary>The base type: the type of every weight no rule changes (llama.cpp's <c>llama_ftype_get_default_type</c>).</summary>
    public DataType Type { get; }

    internal QuantizationMixKind Kind { get; }

    /// <summary>
    /// Whether llama.cpp refuses the mix without an importance matrix (<c>Q2_K_S</c>: its q2_k weights need one).
    /// </summary>
    public bool RequiresImportance => Kind == QuantizationMixKind.Q2_K_S;

    /// <summary>All mixes, in llama-quantize's order.</summary>
    public static IReadOnlyList<QuantizationMix> All { get; } =
    [
        new("Q4_0", DataType.Q4_0, QuantizationMixKind.Q4_0),
        new("Q4_1", DataType.Q4_1, QuantizationMixKind.Q4_1),
        new("Q5_0", DataType.Q5_0, QuantizationMixKind.Q5_0),
        new("Q5_1", DataType.Q5_1, QuantizationMixKind.Q5_1),
        new("Q2_K", DataType.Q2_K, QuantizationMixKind.Q2_K),
        new("Q2_K_S", DataType.Q2_K, QuantizationMixKind.Q2_K_S),
        new("IQ4_NL", DataType.IQ4_NL, QuantizationMixKind.IQ4_NL),
        new("IQ4_XS", DataType.IQ4_XS, QuantizationMixKind.IQ4_XS),
        new("Q3_K_S", DataType.Q3_K, QuantizationMixKind.Q3_K_S),
        new("Q3_K_M", DataType.Q3_K, QuantizationMixKind.Q3_K_M),
        new("Q3_K_L", DataType.Q3_K, QuantizationMixKind.Q3_K_L),
        new("Q4_K_S", DataType.Q4_K, QuantizationMixKind.Q4_K_S),
        new("Q4_K_M", DataType.Q4_K, QuantizationMixKind.Q4_K_M),
        new("Q5_K_S", DataType.Q5_K, QuantizationMixKind.Q5_K_S),
        new("Q5_K_M", DataType.Q5_K, QuantizationMixKind.Q5_K_M),
        new("Q6_K", DataType.Q6_K, QuantizationMixKind.Q6_K),
        new("Q8_0", DataType.Q8_0, QuantizationMixKind.Q8_0),
    ];

    /// <summary>The mix named <paramref name="name"/> (case-insensitive, <c>Q4_K_M</c> or <c>q4_k_m</c>), or <see langword="null"/>.</summary>
    /// <param name="name">The mix name.</param>
    public static QuantizationMix? TryGet(string name)
        => All.FirstOrDefault(m => string.Equals(m.Name, name.Trim(), StringComparison.OrdinalIgnoreCase));

    /// <inheritdoc/>
    public override string ToString() => Name;
}
