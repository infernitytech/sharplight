namespace Sharplight.ThreeD;

/// <summary>
/// The result of <see cref="ISceneReconstructor.ReconstructAsync"/>: the views as the model saw them with their predictions, and the point cloud built from
/// them. The per-view maps are in the model's world frame, OpenCV axes (x right, y down, z forward) with the first camera at the origin; the point cloud is
/// turned to the engine's convention (+Y up, the first camera looking down −Z): (x, y, z) → (x, −y, −z).
/// </summary>
/// <param name="Views">The views in request order.</param>
/// <param name="PointCloud">The coloured points (no triangles) kept by the confidence filter.</param>
public sealed record SceneReconstructionResult(IReadOnlyList<ReconstructedView> Views, Mesh3D PointCloud) : IDisposable
{
    /// <summary>Disposes the views and the point cloud (returns their pooled maps, docs/api/buffers.md). Idempotent.</summary>
    public void Dispose()
    {
        foreach (var view in Views)
        {
            view.Dispose();
        }

        PointCloud.Dispose();
    }

    /// <summary>
    /// The tracks of <see cref="MeshGenerationRequest.TrackQueries"/>: one entry per view, in request order; <see langword="null"/> when the request has no
    /// query points.
    /// </summary>
    public IReadOnlyList<TrackedPoints>? Tracks { get; init; }
}
