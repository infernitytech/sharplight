using System.Text.Json.Serialization;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// How the cache of experts read from disk picks the expert to evict (<see cref="Tasks.ExpertOptions.CachePolicy"/>). In JSON (hosting files)
/// the names, case-insensitive: <c>frequency</c>, <c>segmentedLru</c>.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<ExpertCachePolicy>))]
public enum ExpertCachePolicy
{
    /// <summary>The default: the expert with the fewest uses (counted over every pass, halved as the pool ages), the least recently used among equals.</summary>
    Frequency,

    /// <summary>Round 6's segmented LRU: experts used twice since they were read are protected, the least recently used other goes first.</summary>
    SegmentedLru,
}
