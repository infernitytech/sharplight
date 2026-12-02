using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Collects the numbered parts of tensors that a checkpoint splits (per-expert 2-D tensors <c>experts.{j}.up_proj.weight</c>,
/// row shards <c>shard_{j}.weight</c>, ...) and joins them into one canonical weight each once all parts have been seen.
/// Joining is lazy (no copy up front).
/// </summary>
/// <param name="join">Builds the canonical weight from its name and the parts in index order (for example <see cref="WeightInfo.Stack"/>).</param>
/// <param name="partLabel">What a part is, for error messages (for example "experts").</param>
internal sealed class HfPartJoiner(Func<string, IReadOnlyList<WeightInfo>, WeightInfo> join, string partLabel)
{
    private readonly SortedDictionary<string, SortedDictionary<int, WeightInfo>> _parts = new(StringComparer.Ordinal);

    /// <summary>Per-expert tensors stacked into rank-3 weights [E, N, K].</summary>
    public static HfPartJoiner Experts() => new(WeightInfo.Stack, "experts");

    /// <summary>Row shards concatenated along the first axis.</summary>
    public static HfPartJoiner RowShards() => new(WeightInfo.ConcatRows, "shards");

    /// <summary>Records part <paramref name="index"/> of the joined weight <paramref name="canonicalName"/>.</summary>
    public void Add(string canonicalName, int index, WeightInfo weight)
    {
        if (!_parts.TryGetValue(canonicalName, out var byIndex))
        {
            _parts[canonicalName] = byIndex = [];
        }

        byIndex[index] = weight;
    }

    /// <summary>Adds every joined weight to <paramref name="collector"/>.</summary>
    /// <param name="collector">Receives the joined weights.</param>
    /// <param name="partCount">The number of parts of every weight, or null for any number (parts 0 .. n-1 without gaps).</param>
    /// <exception cref="InvalidDataException">A weight does not have exactly parts 0 .. <paramref name="partCount"/>-1.</exception>
    public void JoinInto(HfWeightCollector collector, int? partCount)
    {
        foreach (var (name, byIndex) in _parts)
        {
            int count = partCount ?? byIndex.Count;
            if (byIndex.Count != count || byIndex.Keys.Max() != count - 1)
            {
                throw new InvalidDataException($"{name}: expected {count} {partLabel}, found {byIndex.Count}.");
            }

            collector.Add(join(name, [.. byIndex.Values]));
        }
    }
}
