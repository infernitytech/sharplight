using System.Numerics;
using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>
/// The input of <see cref="IMeshGenerator.GenerateAsync"/>: an image, several views (<see cref="Images"/>), a prompt, or both, depending on the model
/// (<see cref="MeshGeneratorCapabilities"/>).
/// </summary>
public sealed record MeshGenerationRequest
{
    /// <summary>The object to build, ideally one object on a plain background; <see langword="null"/> for a text-only request.</summary>
    public ImageInput? Image { get; init; }

    /// <summary>
    /// Several views of one scene or object, for reconstruction models that take more than one (<see cref="MeshGeneratorCapabilities.MaxImages"/>; VGGT: photos
    /// from different viewpoints, the first view sets the world frame). When set and not empty it replaces <see cref="Image"/>; a single-image model takes its
    /// first entry. <see langword="null"/> or empty uses <see cref="Image"/> alone.
    /// </summary>
    public IReadOnlyList<ImageInput>? Images { get; init; }

    /// <summary>A description of the object; <see langword="null"/> or empty for an image-only request.</summary>
    public string? Prompt { get; init; }

    /// <summary>
    /// The object's cut-out from <see cref="Image"/>, as an 8-bit alpha channel: one byte per pixel, row-major (<c>Width · Height</c> entries), 0 for background,
    /// 255 for the object, values in between for partly covered pixels (hair, soft edges). Typically the matte of a background-removal model
    /// (BiRefNet / RMBG, <see cref="Vision.SemanticSegmentation.Alpha"/>) or the alpha channel of an RGBA file. Image-to-3D models that cut the object out
    /// use it instead of their own background removal (when <see cref="MeshGenerationOptions.RemoveBackground"/> is not off); <see langword="null"/> lets
    /// the model find the background itself.
    /// </summary>
    public byte[]? ForegroundAlpha { get; init; }

    /// <summary>
    /// Points to track across the views (reconstruction models with a tracking head, <see cref="MeshGeneratorCapabilities.MaxTrackQueries"/> &gt; 0: VGGT),
    /// in pixels of the first view's input image (the first pixel's centre at (0, 0), x right, y down). <see cref="ISceneReconstructor.ReconstructAsync"/>
    /// returns where each lands in every view (<see cref="SceneReconstruction.Tracks"/>). <see langword="null"/> or empty tracks nothing; models
    /// without tracking refuse query points.
    /// </summary>
    public IReadOnlyList<Vector2>? TrackQueries { get; init; }

    /// <summary>The views of this request: <see cref="Images"/> when it has any, else <see cref="Image"/> alone, else none.</summary>
    public IReadOnlyList<ImageInput> Views => Images is { Count: > 0 } images ? images : Image is { } image ? [image] : [];
}
