using Sharplight.Tensors;
using K = Sharplight.Package.QuantizationMixKind;

namespace Sharplight.Package;

/// <summary>
/// llama.cpp's per-weight type choice of a mix (<c>llama_tensor_get_type_impl</c> in src/llama-quant.cpp, llama.cpp HEAD 98cc730 (2026-11)), for the file
/// types of <see cref="QuantizationMix"/>, on canonical weight names. The fallback for rows that are not whole blocks of the chosen type is
/// applied afterwards by <see cref="PackageQuantizer"/>.
/// </summary>
internal static class QuantizationMixRules
{
    /// <summary>
    /// The type llama.cpp gives the weight <paramref name="name"/> (<paramref name="rowElements"/> per row) in <paramref name="mix"/>, or
    /// <see langword="null"/> where llama.cpp keeps the source type (Raon-1 mini's MLA projections at Q6_K / Q8_0).
    /// </summary>
    /// <param name="mix">The mix.</param>
    /// <param name="model">The model facts.</param>
    /// <param name="name">The canonical weight name.</param>
    /// <param name="rowElements">Elements per row (llama.cpp's <c>ne[0]</c>).</param>
    /// <param name="outputType">An explicit output head type (<c>--output-tensor-type</c>), or <see langword="null"/>.</param>
    /// <param name="embeddingType">An explicit token embedding type (<c>--token-embedding-type</c>), or <see langword="null"/>.</param>
    public static DataType? Choose(QuantizationMix mix, QuantizationMixModel model, string name, long rowElements, DataType? outputType, DataType? embeddingType)
    {
        var category = model.Category(name);
        string tail = QuantizationExclusions.Tail(name);
        switch (model.Architecture)
        {
            // GLM-5-Next: the query projections and the NextN input projection (eh_proj) never below q8_0 (every mix type is quantized).
            case QuantizationArchitecture.Glm5Next when tail is "attention.q_down.weight" or "attention.q_up.weight"
                || (name.StartsWith("mtp.", StringComparison.Ordinal) && tail == "fc.weight"):
                return DataType.Q8_0;

            // Raon-1 mini at Q6_K and Q8_0 (where the floors below do not apply): the MLA latent projections stay at the source type.
            case QuantizationArchitecture.Raon1Mini when mix.Kind is K.Q6_K or K.Q8_0 && IsRaonMlaLatent(tail):
                return null;
        }

        var type = Chain(mix, model, name, category, rowElements, outputType, embeddingType);
        return model.Architecture == QuantizationArchitecture.Raon1Mini ? Raon1MiniFloor(mix.Kind, type, category, tail) : type;
    }

    private static bool IsRaonMlaLatent(string tail) => tail is "attention.kv_down.weight" or "attention.k_up.weight" or "attention.v_up.weight";

    /// <summary>
    /// Raon-1 mini's floors after the main chain: attn_output / attn_gate to q8_0 in the Q4 / Q5 K mixes and q6_k in the low mixes, the MLA
    /// projections and the shared expert to q6_k in both, the attention q / k / v (and the RDA output gate ssm_g) to q6_k in the Q4 / Q5 K
    /// mixes. Only raises.
    /// </summary>
    private static DataType Raon1MiniFloor(K ftype, DataType type, WeightCategory category, string tail)
    {
        bool k45 = ftype is K.Q4_K_S or K.Q4_K_M or K.Q5_K_S or K.Q5_K_M;
        bool low = ftype is K.IQ4_XS or K.IQ4_NL or K.Q3_K_S or K.Q3_K_M or K.Q3_K_L or K.IQ3_XXS or K.IQ3_XS or K.IQ3_S or K.IQ3_M or K.Q2_K
            or K.Q2_K_S or K.IQ2_XXS or K.IQ2_XS or K.IQ2_S or K.IQ2_M or K.IQ1_S or K.IQ1_M;
        DataType? floor = null;
        if (category is WeightCategory.AttentionOutput or WeightCategory.AttentionGate)
        {
            floor = k45 ? DataType.Q8_0 : low ? DataType.Q6_K : null;
        }
        else if (tail is "attention.q_down.weight" or "attention.q_up.weight" || IsRaonMlaLatent(tail) || tail.StartsWith("mlp.shared.", StringComparison.Ordinal))
        {
            floor = k45 || low ? DataType.Q6_K : null;
        }
        else if (category is WeightCategory.AttentionQ or WeightCategory.AttentionK or WeightCategory.AttentionV || tail == "linear_attention.gate.weight")
        {
            floor = k45 ? DataType.Q6_K : null;
        }

        return floor is not null && PackageQuantizer.BitsPerElement(type) < PackageQuantizer.BitsPerElement(floor) ? floor : type;
    }

    /// <summary>The generic part of <c>llama_tensor_get_type_impl</c> (every branch that is not keyed on one architecture besides Falcon).</summary>
    private static DataType Chain(QuantizationMix mix, QuantizationMixModel model, string name, WeightCategory category, long rowElements, DataType? outputType,
        DataType? embeddingType)
    {
        var ftype = mix.Kind;
        var type = mix.Type;
        if (model.Architecture == QuantizationArchitecture.MuseSpark && category is WeightCategory.FfnLatent or WeightCategory.AttentionGate
            && PackageQuantizer.BitsPerElement(type) < PackageQuantizer.BitsPerElement(DataType.Q8_0))
        {
            // Muse Spark: the latent projections and the attention output gate are small, so they are raised to q8_0.
            type = DataType.Q8_0;
        }

        bool iqLow = ftype is K.IQ2_XXS or K.IQ2_XS or K.IQ1_S or K.IQ2_S or K.IQ2_M or K.IQ1_M;
        if (category == WeightCategory.Output || (model.TiedEmbeddings && category == WeightCategory.TokenEmbedding))
        {
            if (outputType is not null)
            {
                return outputType;
            }

            if (model.Falcon || rowElements % type.BlockSize != 0)
            {
                return DataType.Q8_0;
            }

            if (iqLow || ftype == K.IQ3_XXS)
            {
                return DataType.Q5_K;
            }

            return type != DataType.Q8_0 ? DataType.Q6_K : type;
        }

        if (category == WeightCategory.TokenEmbedding)
        {
            if (embeddingType is not null)
            {
                return embeddingType;
            }

            return ftype switch
            {
                K.IQ2_XXS or K.IQ2_XS or K.IQ1_S or K.IQ1_M => DataType.Q2_K,
                K.IQ2_S or K.IQ2_M or K.IQ3_XXS => DataType.IQ3_S,
                _ => type,
            };
        }

        int layer = Math.Max(0, QuantizationMixModel.LayerOf(name));
        int layers = Math.Max(1, model.Layers);
        if (iqLow)
        {
            return LowBitIq(ftype, type, model, category, model.FfnDownIndex(name), layers);
        }

        int gqa = model.Gqa;
        switch (category)
        {
            case WeightCategory.AttentionV or WeightCategory.AttentionQkv:
            {
                int i = model.AttentionVIndex(name);
                int n = model.AttentionVCount;
                if (ftype == K.Q2_K)
                {
                    type = gqa >= 4 ? DataType.Q4_K : DataType.Q3_K;
                }
                else if (ftype == K.Q2_K_S && gqa >= 4)
                {
                    type = DataType.Q4_K;
                }
                else if (ftype == K.IQ3_XXS)
                {
                    type = gqa >= 4 ? DataType.Q4_K : !model.HasImportance ? DataType.IQ3_S : DataType.IQ3_XXS;
                }
                else if ((ftype is K.IQ3_XS or K.IQ3_S) && gqa >= 4)
                {
                    type = DataType.Q4_K;
                }
                else if (ftype == K.IQ3_M)
                {
                    type = DataType.Q4_K;
                }
                else if (ftype == K.Q3_K_M)
                {
                    type = i < 2 ? DataType.Q5_K : DataType.Q4_K;
                }
                else if (ftype == K.Q3_K_L)
                {
                    type = DataType.Q5_K;
                }
                else if ((ftype is K.IQ4_NL or K.IQ4_XS) && gqa >= 4)
                {
                    type = DataType.Q5_K;
                }
                else if ((ftype is K.Q4_K_M or K.Q5_K_M) && UseMoreBits(i, n))
                {
                    type = DataType.Q6_K;
                }
                else if (ftype == K.Q4_K_S && i < 4)
                {
                    type = DataType.Q5_K;
                }

                if (model.Is70B && (type == DataType.Q3_K || type == DataType.Q4_K))
                {
                    type = DataType.Q5_K;
                }

                if (model.Experts == 8)
                {
                    type = DataType.Q8_0;
                }

                return type;
            }

            case WeightCategory.AttentionK:
                if (model.Experts == 8)
                {
                    return DataType.Q8_0;
                }

                return ftype switch
                {
                    K.IQ3_XS => DataType.IQ3_XXS,
                    K.IQ3_XXS => DataType.IQ2_S,
                    _ => type,
                };

            case WeightCategory.AttentionQ:
                return ftype switch
                {
                    K.IQ3_XS => DataType.IQ3_XXS,
                    K.IQ3_XXS => DataType.IQ2_S,
                    _ => type,
                };

            case WeightCategory.FfnDown:
                return FfnDown(ftype, type, model, layer, layers);

            case WeightCategory.AttentionOutput:
                return AttentionOutput(ftype, type, model);

            case WeightCategory.FfnGate or WeightCategory.FfnUp:
                return ftype == K.IQ3_XS && layer >= layers / 8 && layer < 7 * layers / 8 ? DataType.IQ3_XXS : type;

            default:
                return type;
        }
    }

    /// <summary>
    /// llama.cpp's branch for the IQ1 / IQ2 mixes (<c>IQ2_XXS</c>, <c>IQ2_XS</c>, <c>IQ2_S</c>, <c>IQ2_M</c>, <c>IQ1_S</c>, <c>IQ1_M</c>),
    /// which replaces the per-category rules of the other mixes. Its <c>ffn_down</c> rule counts tensors (<c>i_ffn_down &lt;
    /// n_ffn_down / 8</c>, <paramref name="ffnDown"/> = <see cref="QuantizationMixModel.FfnDownIndex"/>) against the layer count: with one
    /// <c>ffn_down</c> per layer that is the layer index, with shared experts it is not.
    /// </summary>
    private static DataType LowBitIq(K ftype, DataType type, QuantizationMixModel model, WeightCategory category, int ffnDown, int layers)
    {
        bool iq2s = ftype is K.IQ2_S or K.IQ2_M;
        switch (category)
        {
            case WeightCategory.AttentionV or WeightCategory.AttentionQkv:
                if (model.Gqa >= 4 || model.Experts >= 4)
                {
                    return DataType.Q4_K;
                }

                return iq2s ? DataType.IQ3_S : DataType.Q2_K;

            case WeightCategory.AttentionK when model.Experts == 8:
                return DataType.Q4_K;

            case WeightCategory.FfnDown:
                if (ffnDown < layers / 8)
                {
                    return iq2s ? DataType.IQ3_S : DataType.Q2_K;
                }

                return type;

            case WeightCategory.AttentionOutput:
                if (model.Experts == 8)
                {
                    return DataType.Q5_K;
                }

                return ftype is K.IQ1_S or K.IQ1_M ? DataType.IQ2_XXS : iq2s ? DataType.IQ3_S : type;

            default:
                return type;
        }
    }

    private static DataType FfnDown(K ftype, DataType type, QuantizationMixModel model, int i, int n)
    {
        bool falcon = model.Falcon;
        if (ftype == K.Q2_K)
        {
            return DataType.Q3_K;
        }

        if (ftype == K.Q2_K_S)
        {
            return i < n / 8 ? DataType.Q4_K : type;
        }

        if (ftype == K.IQ3_XXS && !model.HasImportance)
        {
            return i < n / 8 ? DataType.Q4_K : DataType.Q3_K;
        }

        if (ftype == K.Q3_K_M)
        {
            return i < n / 16 ? DataType.Q5_K : !falcon || UseMoreBits(i, n) ? DataType.Q4_K : DataType.Q3_K;
        }

        if (ftype == K.IQ3_M && (i < n / 8 || (model.Experts == 8 && UseMoreBits(i, n))))
        {
            return DataType.Q4_K;
        }

        if (ftype == K.Q3_K_L)
        {
            return falcon ? DataType.Q4_K : DataType.Q5_K;
        }

        if (ftype == K.Q4_K_M)
        {
            if (falcon)
            {
                return i < n / 16 ? DataType.Q6_K : UseMoreBits(i, n) ? DataType.Q5_K : DataType.Q4_K;
            }

            return UseMoreBits(i, n) ? DataType.Q6_K : type;
        }

        if (i < n / 8 && (ftype is K.IQ4_NL or K.IQ4_XS) && !model.HasImportance)
        {
            return DataType.Q5_K;
        }

        if (ftype == K.Q5_K_M && UseMoreBits(i, n))
        {
            return DataType.Q6_K;
        }

        if (ftype == K.Q4_K_S && !falcon && i < n / 8)
        {
            return DataType.Q5_K;
        }

        if ((ftype is K.Q4_0 or K.Q5_0) && model.HasImportance && i < n / 8)
        {
            // llama.cpp's safeguard against unstable first ffn_down layers with an importance matrix.
            return ftype == K.Q4_0 ? DataType.Q4_1 : DataType.Q5_1;
        }

        return type;
    }

    private static DataType AttentionOutput(K ftype, DataType type, QuantizationMixModel model)
    {
        if (model.Falcon)
        {
            return ftype == K.Q3_K_L ? DataType.Q4_K : type;
        }

        if (model.Experts == 8)
        {
            return ftype is K.Q2_K or K.IQ3_XS or K.IQ3_XXS or K.Q3_K_S or K.Q3_K_M or K.IQ4_NL or K.Q4_K_S or K.Q4_K_M or K.IQ3_S or K.IQ3_M
                or K.IQ4_XS ? DataType.Q5_K : type;
        }

        return ftype switch
        {
            K.Q2_K => DataType.Q3_K,
            K.IQ3_XXS => DataType.IQ3_S,
            K.Q3_K_M => DataType.Q4_K,
            K.Q3_K_L => DataType.Q5_K,
            K.IQ3_M => DataType.Q4_K,
            _ => type,
        };
    }

    /// <summary>llama.cpp's <c>use_more_bits</c>: the first and last eighth of the layers and every third layer between.</summary>
    internal static bool UseMoreBits(int i, int n) => i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2;
}
