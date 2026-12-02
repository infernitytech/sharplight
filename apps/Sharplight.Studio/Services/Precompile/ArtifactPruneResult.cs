namespace Sharplight.Studio.Services.Precompile;

/// <summary>What <see cref="IPrecompileService.PruneArtifactSetsAsync"/> did.</summary>
/// <param name="Removed">Artifact sets removed from the section table.</param>
/// <param name="BytesFreed">Bytes the file shrank by when it was compacted, else 0 (the removed sets stay as dead space).</param>
/// <param name="Compacted">Whether the file was compacted.</param>
internal sealed record ArtifactPruneResult(int Removed, long BytesFreed, bool Compacted);
