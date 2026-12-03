using System.Numerics;
using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>
/// The input of <see cref="IMeshGenerator.GenerateAsync"/>: one or several views (<see cref="Views"/>), a prompt, or both, depending on the model
/// (<see cref="MeshGenerationCapabilities"/>).
/// </summary>
public sealed record MeshGenerationRequest
{
    /// <summary>
    /// The views of the object or scene, each with its optional cut-out and side. Single-image models take the first view; multi-view models take up to
    /// <see cref="MeshGenerationCapabilities.MaxImages"/> (VGGT: photos from different viewpoints, the first view sets the world frame; Hunyuan3D-2mv: the
    /// object's sides). Empty for a text-only request.
    /// </summary>
    public IReadOnlyList<MeshGenerationView> Views { get; init; } = [];

    /// <summary>A description of the object; <see langword="null"/> or empty for an image-only request.</summary>
    public string? Prompt { get; init; }

    /// <summary>
    /// Points to track across the views (reconstruction models with a tracking head, <see cref="MeshGenerationCapabilities.MaxTrackQueries"/> &gt; 0: VGGT),
    /// in pixels of the first view's input image (the first pixel's centre at (0, 0), x right, y down). <see cref="ISceneReconstructor.ReconstructAsync"/>
    /// returns where each lands in every view (<see cref="SceneReconstructionResult.Tracks"/>). <see langword="null"/> or empty tracks nothing; models
    /// without tracking refuse query points.
    /// </summary>
    public IReadOnlyList<Vector2>? TrackQueries { get; init; }

    /// <summary>A request for one image, optionally with its cut-out (see <see cref="MeshGenerationView.ForegroundAlpha"/>).</summary>
    /// <param name="image">The image.</param>
    /// <param name="foregroundAlpha">The cut-out, or empty.</param>
    public static MeshGenerationRequest FromImage(ImageInput image, ReadOnlyMemory<byte> foregroundAlpha = default)
        => new() { Views = [new MeshGenerationView(image, foregroundAlpha)] };
}
