namespace Sharplight.ThreeD;

/// <summary>Per-request settings of <see cref="IMeshGenerator"/>. A setting the model does not use is ignored; <see langword="null"/> takes the model's default.</summary>
public sealed record MeshGenerationOptions
{
    /// <summary>Cells per side of the grid the surface is extracted from (marching cubes); higher gives finer detail, more triangles and a slower extraction.</summary>
    public int? Resolution { get; init; }

    /// <summary>
    /// Whether the background of the input image is removed before encoding (image-to-3D models expect the object alone): with the request's
    /// <see cref="MeshGenerationRequest.ForegroundAlpha"/> when it has one, else by the model's own method. Off uses the image as it is and ignores the alpha.
    /// </summary>
    public bool? RemoveBackground { get; init; }

    /// <summary>The share of the input image the object fills after it is cropped and padded (0 to 1).</summary>
    public float? ForegroundRatio { get; init; }

    /// <summary>Denoising steps of diffusion models (Hunyuan3D, TRELLIS).</summary>
    public int? Steps { get; init; }

    /// <summary>Classifier-free guidance scale of diffusion models.</summary>
    public float? GuidanceScale { get; init; }

    /// <summary>Fixes the noise of diffusion models; <see langword="null"/> is random.</summary>
    public long? Seed { get; init; }
}
