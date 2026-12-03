using Sharplight.Runtime.Experts;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A choice of which experts the cache of experts read from disk keeps (<see cref="ExpertCachePolicy"/>).</summary>
/// <param name="Value">The policy.</param>
/// <param name="Name">Shown in the picker.</param>
/// <param name="Description">What the choice does, for the tooltip.</param>
internal sealed record ExpertCachePolicyChoice(ExpertCachePolicy Value, string Name, string Description)
{
    /// <summary>The choices, the engine's default first.</summary>
    public static IReadOnlyList<ExpertCachePolicyChoice> All { get; } =
    [
        new(ExpertCachePolicy.Frequency, "Frequency", "Keeps the most often routed experts."),
        new(ExpertCachePolicy.SegmentedLru, "Segmented LRU", "Keeps recently used experts, protecting those used twice; follows a changing topic faster."),
    ];
}
