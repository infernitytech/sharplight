using Sharplight.Runtime;

namespace Sharplight.Hosting.Fit;

/// <summary>
/// A conservative footprint of a model that is not downloaded yet, for <see cref="IModelHostManager.PlanFit(ModelFootprint, FitPlacement?)"/>
/// before anything is fetched: the download size as weights, the KV cache from the dimensions when they are known (else a generous share
/// of the weights), and an activation allowance. Only an approximation of what the engine computes from the files
/// (<see cref="IModelHostManager.PlanFit(HostedModelOptions, CancellationToken)"/>).
/// </summary>
public static class FootprintEstimate
{
    private const long MiB = 1L << 20;

    /// <summary>The estimated footprint.</summary>
    /// <param name="downloadBytes">The model's download size (weights, plus a vision projector when it has one).</param>
    /// <param name="context">The context length per sequence, in tokens.</param>
    /// <param name="slots">Parallel sequences.</param>
    /// <param name="kvCacheType">The KV cache type (<c>f16</c>, <c>q8_0</c>, <c>q4_0</c>, <c>f8e4m3_b32</c>, <c>f8e4m3</c>, <c>f32</c>).</param>
    /// <param name="batchTokens">Rows per prompt pass.</param>
    /// <param name="layers">Layers with a KV cache, when known.</param>
    /// <param name="kvElementsPerTokenLayer">KV cache elements per token and layer (keys and values), when known.</param>
    /// <param name="hiddenSize">The hidden size, when known.</param>
    /// <param name="vocabularySize">The vocabulary size, when known.</param>
    /// <returns>The footprint.</returns>
    public static ModelFootprint Approximate(long downloadBytes, int context, int slots, string kvCacheType, int batchTokens,
        int? layers = null, long? kvElementsPerTokenLayer = null, int? hiddenSize = null, int? vocabularySize = null)
    {
        long weights = Math.Max(0, downloadBytes);
        context = Math.Max(1, context);
        slots = Math.Max(1, slots);
        long kv;
        if (layers is { } layerCount && kvElementsPerTokenLayer is { } perTokenLayer)
        {
            kv = (long)(layerCount * perTokenLayer * (double)context * slots * KvBytesPerElement(kvCacheType));
        }
        else
        {
            // Unknown dimensions: a tenth of the weights per 8k tokens of context and slot, at least 256 MiB.
            kv = (long)(Math.Max(256 * MiB, weights * 0.1) * (context / 8192.0) * slots);
        }

        long batch = Math.Max(16, batchTokens);
        long hidden = hiddenSize is { } size
            ? batch * size * sizeof(float) * 24
            : (long)(weights * 0.02);
        long logits = vocabularySize is { } vocabulary ? (long)vocabulary * slots * sizeof(float) * 2 : 64 * MiB;
        return new ModelFootprint(weights, kv, (256 * MiB) + hidden + logits);
    }

    /// <summary>Bytes per KV cache element of a cache type (block-quantized types with their scales; unknown types count as f16).</summary>
    /// <param name="type">The KV cache type name.</param>
    /// <returns>The bytes.</returns>
    public static double KvBytesPerElement(string type) => type switch
    {
        "f32" => 4,
        "q8_0" => 34.0 / 32,
        "f8e4m3_b32" => 36.0 / 32,
        "f8e4m3" => 1,
        "q4_0" => 18.0 / 32,
        _ => 2,
    };
}
