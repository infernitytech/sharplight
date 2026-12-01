namespace Sharplight.Families.Tests;

/// <summary>
/// <see cref="WindowKvPrecompileTests"/> counts the kernels compiled during a load (<see cref="Shaders.SlangCompiler.Statistics"/>, a process-wide
/// count), so it runs apart from the other test collections.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class WindowKvPrecompileCollection
{
    /// <summary>The collection name.</summary>
    public const string Name = "Window KV precompilation";
}
