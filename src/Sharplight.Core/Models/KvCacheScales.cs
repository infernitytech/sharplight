using System.Globalization;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// The static per-tensor scales of <c>f8e4m3</c> KV caches (#1975): a checkpoint that declares an FP8 KV cache with calibrated
/// <c>k_scale</c> / <c>v_scale</c> tensors records them per layer (<see cref="CanonicalKeys.KvCacheKeyScales"/> /
/// <see cref="CanonicalKeys.KvCacheValueScales"/>); every load sets them on the layers' <c>f8e4m3</c> caches
/// (<see cref="StateDefinition.KvScale"/>), which the cache writes divide by and the attention kernels multiply back, as vLLM does.
/// </summary>
internal static class KvCacheScales
{
    /// <summary>
    /// Sets <see cref="StateDefinition.KvScale"/> of the <c>f8e4m3</c> key / value caches named <c>layers.{i}.k_cache</c> /
    /// <c>layers.{i}.v_cache</c> of <paramref name="definition"/> (its states and those its graphs and subgraphs read) to layer i's recorded
    /// scale. Other states (drafter, MTP and cross-attention caches, other cache types) keep 1. No-op without recorded scales.
    /// </summary>
    /// <param name="definition">The built or stored definition.</param>
    /// <returns><paramref name="definition"/>.</returns>
    public static ModelDefinition Apply(ModelDefinition definition)
    {
        var keys = Scales(definition.SourceMetadata, CanonicalKeys.KvCacheKeyScales);
        var values = Scales(definition.SourceMetadata, CanonicalKeys.KvCacheValueScales);
        if (keys is null && values is null)
        {
            return definition;
        }

        var states = new HashSet<StateDefinition>(definition.States, ReferenceEqualityComparer.Instance);
        foreach (var graph in definition.Graphs.Values.SelectMany(WithSubgraphs))
        {
            foreach (var v in graph.Nodes.SelectMany(n => n.Inputs.Concat(n.Writes)))
            {
                if (v.State is { } s)
                {
                    states.Add(s);
                }
            }
        }

        foreach (var s in states)
        {
            if (s.Type == DataType.F8E4M3 && Layer(s) is { } layer)
            {
                var scales = s.Kind == StateKind.KeyCache ? keys : values;
                s.KvScale = scales is not null && layer < scales.Length ? scales[layer] : 1f;
            }
        }

        return definition;
    }

    /// <summary>
    /// Whether <paramref name="scale"/> is usable as an <c>f8e4m3</c> cache scale: positive and finite.
    /// </summary>
    /// <param name="scale">The checkpoint's scale.</param>
    public static bool Usable(float scale) => float.IsFinite(scale) && scale > 0f;

    private static float[]? Scales(IReadOnlyDictionary<string, object> metadata, string key)
        => metadata.TryGetValue(key, out var v) && v is float[] scales ? scales : null;

    /// <summary>Layer i of a cache state named <c>layers.{i}.k_cache</c> (key cache) or <c>layers.{i}.v_cache</c> (value cache), else null.</summary>
    private static int? Layer(StateDefinition s)
    {
        string suffix = s.Kind switch
        {
            StateKind.KeyCache => ".k_cache",
            StateKind.ValueCache => ".v_cache",
            _ => "",
        };
        const string Prefix = "layers.";
        if (suffix.Length == 0 || !s.Name.StartsWith(Prefix, StringComparison.Ordinal) || !s.Name.EndsWith(suffix, StringComparison.Ordinal))
        {
            return null;
        }

        var index = s.Name.AsSpan(Prefix.Length, s.Name.Length - Prefix.Length - suffix.Length);
        return int.TryParse(index, NumberStyles.None, CultureInfo.InvariantCulture, out int layer) ? layer : null;
    }

    private static IEnumerable<ComputeGraph> WithSubgraphs(ComputeGraph g)
        => g.Nodes.SelectMany(n => n.Attributes.Select(a => a.Value).OfType<ComputeGraph>()).SelectMany(WithSubgraphs).Prepend(g);
}
