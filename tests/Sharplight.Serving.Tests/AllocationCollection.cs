namespace Sharplight.Serving.Tests;

/// <summary>
/// Tests that measure process-wide allocations (<see cref="GC.GetTotalAllocatedBytes(bool)"/>; the requests run on thread-pool threads, so the
/// per-thread counter does not see them): they run alone, without other test classes allocating at the same time (#1517).
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class AllocationCollection
{
    /// <summary>The collection's name.</summary>
    public const string Name = "Allocation";
}
