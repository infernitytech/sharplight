namespace Sharplight.Cuda.Tests;

/// <summary>Runs <see cref="ReusableDriverMemoryTests"/> alone: it compares the GPU's free memory before and after, which other tests change.</summary>
[CollectionDefinition(nameof(ReusableDriverMemoryTests), DisableParallelization = true)]
public sealed class ReusableDriverMemoryCollection;
