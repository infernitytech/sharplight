using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The static per-tensor scale of the <c>f8e4m3</c> cache state <paramref name="cache"/> (#1975, <see cref="Models.StateDefinition.KvScale"/>):
    /// its codes are of the values divided by it. 1 for every other value.
    /// </summary>
    private static float KvScale(Value cache) => cache.Type == DataType.F8E4M3 && cache.State is { } s ? s.KvScale : 1f;

    /// <summary>1 / <see cref="KvScale"/>: the factor cache writes multiply the values by before their E4M3 codes (as the CPU provider does).</summary>
    private static float InverseKvScale(Value cache) => 1f / KvScale(cache);

    /// <summary>
    /// The trailing scalars of an attention launch over <c>f8e4m3</c> caches (#1975): the key and the value cache's static scales
    /// (attention.slang <c>Params.kvks</c> / <c>kvvs</c> under <c>KV_FP8_PT</c>, <c>attn_decode_native.cu</c> / <c>attn_prefill_native.cu</c>
    /// under <c>ND_KVF8</c> / <c>FN_KVF8</c> 2); none for other cache types.
    /// </summary>
    private static KernelArg[] KvScaleArgs(AttentionPlan plan)
        => plan.K.Type == DataType.F8E4M3
            ? [new FloatArg(KvScale(plan.Node.Inputs[1])), new FloatArg(KvScale(plan.Node.Inputs[2]))]
            : [];
}
