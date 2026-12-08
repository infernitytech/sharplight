namespace Sharplight.Cpu.Tests;

/// <summary>
/// Test classes that write the process-wide <c>CpuParallel.Threads</c> (directly or through
/// <c>DeviceOptions.Threads</c> / <c>CpuProviderOptions.Threads</c>). The collection is not parallelized, so xUnit runs
/// it alone after the parallel collections: its classes neither see each other's thread count nor change it under
/// other tests (#1540). Add <c>[Collection(CpuThreadsCollection.Name)]</c> to any new class that sets the thread count.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class CpuThreadsCollection
{
    public const string Name = "CpuThreads";
}
