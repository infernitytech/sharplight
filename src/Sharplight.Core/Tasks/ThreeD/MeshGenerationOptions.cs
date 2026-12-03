namespace Sharplight.ThreeD;

/// <summary>
/// Per-request settings of <see cref="IMeshGenerator"/>: the grid and image settings every image-to-3D model shares, plus one sub-record per model family
/// (<see cref="Diffusion"/>, <see cref="Reconstruction"/>). A setting the model does not use is ignored; <see langword="null"/> takes the model's default.
/// </summary>
public sealed record MeshGenerationOptions
{
    /// <summary>Cells per side of the grid the surface is extracted from (marching cubes); higher gives finer detail, more triangles and a slower extraction.</summary>
    public int? Resolution { get; init; }

    /// <summary>
    /// Whether the background of the input image is removed before encoding (image-to-3D models expect the object alone): with the view's
    /// <see cref="MeshGenerationView.ForegroundAlpha"/> when it has one, else by the model's own method. Off uses the image as it is and ignores the alpha.
    /// </summary>
    public bool? RemoveBackground { get; init; }

    /// <summary>The share of the input image the object fills after it is cropped and padded (0 to 1).</summary>
    public float? ForegroundRatio { get; init; }

    /// <summary>Settings of diffusion shape models; <see langword="null"/> takes all defaults.</summary>
    public MeshDiffusionOptions? Diffusion { get; init; }

    /// <summary>Settings of multi-view reconstruction models; <see langword="null"/> takes all defaults.</summary>
    public SceneReconstructionOptions? Reconstruction { get; init; }
}
