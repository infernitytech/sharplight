using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Helpers over the weight names of a <see cref="ModelSource"/>.</summary>
internal static class ModelSourceWeights
{
    /// <summary>The number of consecutive layers <c>{prefix}0.</c>, <c>{prefix}1.</c>, ... that have weights.</summary>
    /// <param name="src">The model source.</param>
    /// <param name="prefix">The weight name prefix before the layer index.</param>
    internal static int CountLayers(ModelSource src, string prefix)
    {
        int count = 0;
        while (src.Weights.Keys.Any(k => k.StartsWith($"{prefix}{count}.", StringComparison.Ordinal)))
        {
            count++;
        }

        return count;
    }
}
