namespace Sharplight.ThreeD;

/// <summary>The answer of <see cref="IMeshGenerator.GenerateAsync"/>.</summary>
/// <param name="Mesh">The generated triangle mesh or point cloud.</param>
/// <param name="Seed">The seed the noise was drawn from (the request's <see cref="MeshDiffusionOptions.Seed"/>, or the random one picked); 0 for models that draw no noise.</param>
public sealed record MeshGenerationResult(Mesh3D Mesh, long Seed = 0) : IDisposable
{
    /// <summary>Disposes the mesh (returns its pooled buffers, docs/api/buffers.md). Idempotent.</summary>
    public void Dispose() => Mesh.Dispose();
}
