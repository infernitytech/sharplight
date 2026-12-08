using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Merging of a companion checkpoint's parts into the canonical weights and metadata of a transformer-only model.</summary>
internal static class CompanionMerge
{
    /// <summary>Replaces the weights under <paramref name="weightPrefix"/> and the metadata under <paramref name="metadataPrefixes"/> with the companion's.</summary>
    internal static void Take(ModelSource source, Dictionary<string, WeightInfo> weights, Dictionary<string, object> metadata, string weightPrefix,
        IReadOnlyList<string> metadataPrefixes)
    {
        foreach (string name in weights.Keys.Where(n => n.StartsWith(weightPrefix, StringComparison.Ordinal)).ToList())
        {
            weights.Remove(name);
        }

        foreach (var (name, weight) in source.Weights)
        {
            if (name.StartsWith(weightPrefix, StringComparison.Ordinal))
            {
                weights[name] = weight;
            }
        }

        foreach (string prefix in metadataPrefixes)
        {
            foreach (string key in metadata.Keys.Where(k => k.StartsWith(prefix, StringComparison.Ordinal)).ToList())
            {
                metadata.Remove(key);
            }

            foreach (var (key, value) in source.Metadata)
            {
                if (key.StartsWith(prefix, StringComparison.Ordinal))
                {
                    metadata[key] = value;
                }
            }
        }
    }
}
