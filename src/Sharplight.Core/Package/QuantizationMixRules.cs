using Sharplight.Tensors;
using K = Sharplight.Package.QuantizationMixKind;

namespace Sharplight.Package;

/// <summary>
/// llama.cpp's per-weight type choice of a mix (<c>llama_tensor_get_type_impl</c> in src/llama-quant.cpp, llama.cpp b12798), for the file
/// types of <see cref="QuantizationMix"/>, on canonical weight names. The fallback for rows that are not whole blocks of the chosen type is
/// applied afterwards by <see cref="PackageQuantizer"/>.
/// </summary>
internal static class QuantizationMixRules
{
    /// <summary>The type llama.cpp gives the weight <paramref name="name"/> (<paramref name="rowElements"/> per row) in <paramref name="mix"/>.</summary>
    /// <param name="mix">The mix.</param>
    /// <param name="model">The model facts.</param>
    /// <param name="name">The canonical weight name.</param>
    /// <param name="rowElements">Elements per row (llama.cpp's <c>ne[0]</c>).</param>
    /// <param name="outputType">An explicit output head type (<c>--output-tensor-type</c>), or <see langword="null"/>.</param>
    /// <param name="embeddingType">An explicit token embedding type (<c>--token-embedding-type</c>), or <see langword="null"/>.</param>
    public static DataType Choose(QuantizationMix mix, QuantizationMixModel model, string name, long rowElements, DataType? outputType, DataType? embeddingType)
    {
        var category = QuantizationMixModel.CategoryOf(name);
        var ftype = mix.Kind;
        var type = mix.Type;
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

            return type != DataType.Q8_0 ? DataType.Q6_K : type;
        }

        if (category == WeightCategory.TokenEmbedding)
        {
            return embeddingType ?? type;
        }

        int layer = Math.Max(0, QuantizationMixModel.LayerOf(name));
        int layers = Math.Max(1, model.Layers);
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
                return model.Experts == 8 ? DataType.Q8_0 : type;

            case WeightCategory.FfnDown:
                return FfnDown(ftype, type, model, layer, layers);

            case WeightCategory.AttentionOutput:
                return AttentionOutput(ftype, type, model);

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

        if (ftype == K.Q3_K_M)
        {
            return i < n / 16 ? DataType.Q5_K : !falcon || UseMoreBits(i, n) ? DataType.Q4_K : DataType.Q3_K;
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
            return ftype is K.Q2_K or K.Q3_K_S or K.Q3_K_M or K.IQ4_NL or K.Q4_K_S or K.Q4_K_M or K.IQ4_XS ? DataType.Q5_K : type;
        }

        return ftype switch
        {
            K.Q2_K => DataType.Q3_K,
            K.Q3_K_M => DataType.Q4_K,
            K.Q3_K_L => DataType.Q5_K,
            _ => type,
        };
    }

    /// <summary>llama.cpp's <c>use_more_bits</c>: the first and last eighth of the layers and every third layer between.</summary>
    internal static bool UseMoreBits(int i, int n) => i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2;
}
