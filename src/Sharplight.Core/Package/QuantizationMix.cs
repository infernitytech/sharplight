using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// A llama.cpp-style quantization mix (<c>llama-quantize</c>'s file types such as Q4_K_M): a default weight type plus the per-weight
/// rules of llama-quant.cpp's <c>llama_tensor_get_type</c> — the vocabulary head (and a tied embedding table) at q6_k, value
/// projections and MLP down projections of some layers at more bits, attention outputs of low-bit mixes raised, ... The rules are
/// written on the canonical weight names (<c>layers.N.attention.v.weight</c>, <c>layers.N.mlp.down.weight</c>, <c>lm_head.weight</c>,
/// <c>token_embedding.weight</c>), so a package converted from a GGUF and re-quantized with a mix gets the types llama-quantize gives
/// the same weights. Architecture-specific exceptions of llama.cpp (Falcon, the 70B-class value rule, per-architecture floors) are not
/// modelled; weights llama.cpp never quantizes (MoE routers, shared-expert input gates) are kept.
/// </summary>
public sealed class QuantizationMix
{
    private QuantizationMix(string name, DataType defaultType, string description)
    {
        Name = name;
        DefaultType = defaultType;
        Description = description;
    }

    /// <summary>The mix name, lower case as llama-quantize's file type (<c>q4_k_m</c>).</summary>
    public string Name { get; }

    /// <summary>The type of every weight no rule raises.</summary>
    public DataType DefaultType { get; }

    /// <summary>A one-line summary.</summary>
    public string Description { get; }

    /// <summary>Whether the mix needs an importance matrix for its default-type weights (Q2_K_S, as in llama.cpp).</summary>
    public bool RequiresImportance => Name == "q2_k_s";

    /// <summary>Every supported mix.</summary>
    public static IReadOnlyList<QuantizationMix> All { get; } =
    [
        new("q2_k", DataType.Q2_K, "q2_k; value / attention-output q3_k-q4_k, down q3_k, head q6_k"),
        new("q2_k_s", DataType.Q2_K, "q2_k (needs an importance matrix); value q4_k with GQA >= 4, first down layers q4_k, head q6_k"),
        new("q3_k_s", DataType.Q3_K, "q3_k; head q6_k"),
        new("q3_k_m", DataType.Q3_K, "q3_k; value q4_k-q5_k, attention output q4_k, down q4_k-q5_k, head q6_k"),
        new("q3_k_l", DataType.Q3_K, "q3_k; value, attention output and down q5_k, head q6_k"),
        new("q4_0", DataType.Q4_0, "q4_0; head q6_k"),
        new("q4_1", DataType.Q4_1, "q4_1; head q6_k"),
        new("q5_0", DataType.Q5_0, "q5_0; head q6_k"),
        new("q5_1", DataType.Q5_1, "q5_1; head q6_k"),
        new("iq4_nl", DataType.IQ4_NL, "iq4_nl; value q5_k with GQA >= 4, first down layers q5_k without imatrix, head q6_k"),
        new("iq4_xs", DataType.IQ4_XS, "iq4_xs; value q5_k with GQA >= 4, first down layers q5_k without imatrix, head q6_k"),
        new("q4_k_s", DataType.Q4_K, "q4_k; first value / down layers q5_k, head q6_k"),
        new("q4_k_m", DataType.Q4_K, "q4_k; value and down q6_k in half the layers, head q6_k"),
        new("q5_k_s", DataType.Q5_K, "q5_k; head q6_k"),
        new("q5_k_m", DataType.Q5_K, "q5_k; value and down q6_k in half the layers, head q6_k"),
        new("q6_k", DataType.Q6_K, "q6_k everywhere"),
        new("q8_0", DataType.Q8_0, "q8_0 everywhere"),
    ];

    /// <summary>The mix called <paramref name="name"/> (case-insensitive), or <see langword="null"/>.</summary>
    public static QuantizationMix? TryGet(string name)
        => All.FirstOrDefault(m => string.Equals(m.Name, name.Trim(), StringComparison.OrdinalIgnoreCase));

    /// <inheritdoc/>
    public override string ToString() => Name;

    /// <summary>
    /// The type for one weight (llama-quant.cpp's llama_tensor_get_type_impl for this file type), advancing the counters of
    /// <paramref name="state"/> as llama.cpp does.
    /// </summary>
    /// <param name="category">The weight's category.</param>
    /// <param name="name">The canonical weight name.</param>
    /// <param name="rowElements">Elements per row (llama.cpp ne[0]).</param>
    /// <param name="state">Model facts and counters.</param>
    internal DataType Choose(WeightCategory category, string name, long rowElements, QuantizationMixState state)
    {
        var type = DefaultType;
        if (category == WeightCategory.Output || (state.TiedEmbeddings && category == WeightCategory.TokenEmbedding))
        {
            if (rowElements % type.BlockSize != 0)
            {
                return DataType.Q8_0;
            }

            return type != DataType.Q8_0 ? DataType.Q6_K : type;
        }

        switch (category)
        {
            case WeightCategory.AttentionV or WeightCategory.AttentionQkv:
                type = ValueProjection(type, state);
                state.AttentionVIndex++;
                break;
            case WeightCategory.AttentionK when state.ExpertCount == 8:
                type = DataType.Q8_0;
                break;
            case WeightCategory.FfnDown:
                type = DownProjection(type, name, state);
                state.FfnDownIndex++;
                break;
            case WeightCategory.AttentionOutput:
                type = AttentionOutput(type, state);
                break;
        }

        return type;
    }

    private static bool UseMoreBits(int layer, int layers) => layer < layers / 8 || layer >= 7 * layers / 8 || (layer - layers / 8) % 3 == 2;

    private DataType ValueProjection(DataType type, QuantizationMixState s)
    {
        int gqa = s.HeadsPerKvHead;
        switch (Name)
        {
            case "q2_k":
                type = gqa >= 4 ? DataType.Q4_K : DataType.Q3_K;
                break;
            case "q2_k_s" when gqa >= 4:
                type = DataType.Q4_K;
                break;
            case "q3_k_m":
                type = s.AttentionVIndex < 2 ? DataType.Q5_K : DataType.Q4_K;
                break;
            case "q3_k_l":
                type = DataType.Q5_K;
                break;
            case "iq4_nl" or "iq4_xs" when gqa >= 4:
                type = DataType.Q5_K;
                break;
            case "q4_k_m" or "q5_k_m" when UseMoreBits(s.AttentionVIndex, s.AttentionVCount):
                type = DataType.Q6_K;
                break;
            case "q4_k_s" when s.AttentionVIndex < 4:
                type = DataType.Q5_K;
                break;
        }

        return s.ExpertCount == 8 ? DataType.Q8_0 : type;
    }

    private DataType DownProjection(DataType type, string name, QuantizationMixState s)
    {
        // Experts need not be consecutive, so MoE models take the layer from the name (llama.cpp layer_info).
        int layer = s.ExpertCount > 1 ? WeightCategories.LayerOf(name) : s.FfnDownIndex;
        int layers = s.LayerCount;
        if (s.ExpertCount > 1 && (layer < 0 || layer >= layers))
        {
            throw new InvalidDataException($"Bad layer {layer} for weight {name}; the model has {layers} layers.");
        }

        return Name switch
        {
            "q2_k" => DataType.Q3_K,
            "q2_k_s" => layer < layers / 8 ? DataType.Q4_K : type,
            "q3_k_m" => layer < layers / 16 ? DataType.Q5_K : DataType.Q4_K,
            "q3_k_l" => DataType.Q5_K,
            "q4_k_m" => UseMoreBits(layer, layers) ? DataType.Q6_K : type,
            "iq4_nl" or "iq4_xs" => layer < layers / 8 && !s.HasImportance ? DataType.Q5_K : type,
            "q5_k_m" => UseMoreBits(layer, layers) ? DataType.Q6_K : type,
            "q4_k_s" => layer < layers / 8 ? DataType.Q5_K : type,
            "q4_0" => s.HasImportance && layer < layers / 8 ? DataType.Q4_1 : type,
            "q5_0" => s.HasImportance && layer < layers / 8 ? DataType.Q5_1 : type,
            _ => type,
        };
    }

    private DataType AttentionOutput(DataType type, QuantizationMixState s)
    {
        if (s.ExpertCount == 8)
        {
            return Name is "q2_k" or "q3_k_s" or "q3_k_m" or "iq4_nl" or "q4_k_s" or "q4_k_m" or "iq4_xs" ? DataType.Q5_K : type;
        }

        return Name switch
        {
            "q2_k" => DataType.Q3_K,
            "q3_k_m" => DataType.Q4_K,
            "q3_k_l" => DataType.Q5_K,
            _ => type,
        };
    }
}
