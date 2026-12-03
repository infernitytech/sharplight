namespace Sharplight.ThreeD;

/// <summary>What an <see cref="IMeshGenerator"/> takes and produces; the values it uses for unset settings are in <see cref="MeshGenerationDefaults"/>.</summary>
/// <param name="SupportsImage">The model takes an input image (image-to-3D, reconstruction).</param>
/// <param name="SupportsPrompt">The model takes a text prompt (text-to-3D, or a prompt that guides an image).</param>
/// <param name="Output">Whether the result is a triangle mesh or a point cloud.</param>
/// <param name="SupportsColors">The result carries vertex colours.</param>
/// <param name="SupportsDenoising">The model denoises in steps (diffusion: Hunyuan3D, TRELLIS), so <see cref="MeshGenerationOptions.Diffusion"/> applies.</param>
/// <param name="MaxImages">The most views one request may carry in <see cref="MeshGenerationRequest.Views"/> (1 for single-image models; multi-view
/// reconstruction models such as VGGT take several and also implement <see cref="ISceneReconstructor"/>).</param>
public sealed record MeshGenerationCapabilities(bool SupportsImage, bool SupportsPrompt, MeshOutputKind Output, bool SupportsColors = true, bool SupportsDenoising = false,
    int MaxImages = 1)
{
    /// <summary>
    /// The most query points one request may carry in <see cref="MeshGenerationRequest.TrackQueries"/> (reconstruction models with a tracking head, such as
    /// VGGT); 0 when the model does not track points.
    /// </summary>
    public int MaxTrackQueries { get; init; }
}
