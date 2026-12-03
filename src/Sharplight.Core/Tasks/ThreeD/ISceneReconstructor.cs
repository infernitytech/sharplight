namespace Sharplight.ThreeD;

/// <summary>
/// A multi-view reconstruction model (VGGT): several photos of a scene in, per view a depth map, a world point map, confidences and the camera out, plus the
/// coloured point cloud <see cref="IMeshGenerator.GenerateAsync"/> returns (<see cref="MeshGenerationResult.Mesh"/>). Resolve it like any task client
/// (<c>TaskClientProvider.Create&lt;ISceneReconstructor&gt;(model)</c>) or test an <see cref="IMeshGenerator"/> for it.
/// </summary>
public interface ISceneReconstructor : IMeshGenerator
{
    /// <summary>Reconstructs the scene the views of <paramref name="request"/> show.</summary>
    /// <param name="request">The views (<see cref="MeshGenerationRequest.Views"/>).</param>
    /// <param name="options">The point cloud's settings (<see cref="SceneReconstructionOptions.ConfidencePercentile"/>, <see cref="SceneReconstructionOptions.PointSource"/>,
    /// <see cref="SceneReconstructionOptions.ViewFit"/>), or <see langword="null"/> for the defaults.</param>
    /// <param name="progress">Receives the share done (0 to 1), or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops the reconstruction between stages.</param>
    /// <exception cref="ArgumentException">The request has no view or more than <see cref="MeshGenerationCapabilities.MaxImages"/>.</exception>
    public Task<SceneReconstructionResult> ReconstructAsync(MeshGenerationRequest request, SceneReconstructionOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default);
}
