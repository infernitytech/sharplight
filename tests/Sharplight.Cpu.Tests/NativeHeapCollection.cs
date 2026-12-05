namespace Sharplight.Cpu.Tests;

/// <summary>
/// Test classes that measure the process's resident memory (<see cref="NativeHeapTrimTests"/>, #1632). Not parallelized, so xUnit runs it
/// alone after the parallel collections and other tests' allocations do not move the figures.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class NativeHeapCollection
{
    public const string Name = "NativeHeap";
}
