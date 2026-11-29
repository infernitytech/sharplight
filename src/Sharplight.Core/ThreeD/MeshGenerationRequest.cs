using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>The input of <see cref="IMeshGenerator.GenerateAsync"/>: an image, a prompt, or both, depending on the model (<see cref="MeshGeneratorCapabilities"/>).</summary>
public sealed record MeshGenerationRequest
{
    /// <summary>The object to build, ideally one object on a plain background; <see langword="null"/> for a text-only request.</summary>
    public ImageInput? Image { get; init; }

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
}
