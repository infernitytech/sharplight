namespace Sharplight.ThreeD;

/// <summary>
/// A multi-view reconstruction model (VGGT): several photos of a scene in, per view a depth map, a world point map, confidences and the camera out, plus the
/// coloured point cloud <see cref="IMeshGenerator.GenerateAsync"/> returns. Resolve it like any task client
/// (<c>TaskClientProvider.Create&lt;ISceneReconstructor&gt;(model)</c>) or test an <see cref="IMeshGenerator"/> for it.
/// </summary>
public interface ISceneReconstructor : IMeshGenerator
{
    /// <summary>Reconstructs the scene the views of <paramref name="request"/> show.</summary>
    /// <param name="request">The views (<see cref="MeshGenerationRequest.Views"/>: <see cref="MeshGenerationRequest.Images"/>, or <see cref="MeshGenerationRequest.Image"/> alone).</param>
    /// <param name="options">The point cloud's settings (<see cref="MeshGenerationOptions.ConfidencePercentile"/>, <see cref="MeshGenerationOptions.PointSource"/>,
    /// <see cref="MeshGenerationOptions.ViewFit"/>), or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Receives the share done (0 to 1), or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops the reconstruction between stages.</param>
    /// <exception cref="ArgumentException">The request has no view or more than <see cref="MeshGeneratorCapabilities.MaxImages"/>.</exception>
    public Task<SceneReconstruction> ReconstructAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default);
}
