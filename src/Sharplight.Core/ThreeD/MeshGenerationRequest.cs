using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>The input of <see cref="IMeshGenerator.GenerateAsync"/>: an image, a prompt, or both, depending on the model (<see cref="MeshGeneratorCapabilities"/>).</summary>
public sealed record MeshGenerationRequest
{
    /// <summary>The object to build, ideally one object on a plain background; <see langword="null"/> for a text-only request.</summary>
    public ImageInput? Image { get; init; }

    /// <summary>A description of the object; <see langword="null"/> or empty for an image-only request.</summary>
    public string? Prompt { get; init; }
}
