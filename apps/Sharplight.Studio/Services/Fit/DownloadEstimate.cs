using Sharplight.Hosting.Fit;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Hub;

namespace Sharplight.Studio.Services.Fit;

/// <summary>
/// A conservative footprint of a model that is not downloaded yet (<see cref="FootprintEstimate"/> with the default load settings): the download size as weights, the KV cache from the dimensions
/// when they could be read (else a generous share of the weights), and an activation allowance. Only an approximation of what
/// <see cref="Runtime.IModelRuntime.EstimateFootprintAsync"/> computes once the model is on disk.
/// </summary>
internal static class DownloadEstimate
{
    /// <summary>The context the estimate assumes: the default load context, at most what the model was trained for.</summary>
    /// <param name="shape">The dimensions, when known.</param>
    /// <param name="settings">The default load settings.</param>
    public static int Context(ModelShape? shape, LoadSettings settings)
        => Math.Max(256, Math.Min(settings.ContextLength, shape?.ContextLength ?? int.MaxValue));

    /// <summary>The estimated footprint.</summary>
    /// <param name="downloadBytes">The variant's download size (weights, plus a vision projector when it has one).</param>
    /// <param name="shape">The dimensions, when they could be read.</param>
    /// <param name="settings">The default load settings (context, slots, KV cache type, batch); an Auto KV cache is sized as f16 (conservative:
    /// a checkpoint that declares an FP8 cache gets a smaller one).</param>
    public static ModelFootprint Estimate(long downloadBytes, ModelShape? shape, LoadSettings settings)
        => FootprintEstimate.Approximate(downloadBytes, Context(shape, settings), settings.Slots, settings.ConcreteKvCacheType(), settings.BatchTokens,
            shape?.Layers, shape?.KvElementsPerTokenLayer, shape?.HiddenSize, shape?.VocabularySize);

    /// <summary>Bytes per KV cache element of a cache type (block-quantized types with their scales).</summary>
    /// <param name="type">The KV cache type name.</param>
    public static double KvBytesPerElement(string type) => FootprintEstimate.KvBytesPerElement(type);
}
