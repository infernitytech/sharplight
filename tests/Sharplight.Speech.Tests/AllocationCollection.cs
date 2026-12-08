using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// <see cref="LiveStepAllocationTests"/> counts the bytes allocated on a live step's thread; while other classes run, that thread also helps run their
/// CPU kernels (the shared parallel pool), which multiplies the count, so it runs apart from them.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class AllocationCollection
{
    /// <summary>The collection name.</summary>
    public const string Name = "Allocation measurements";
}
