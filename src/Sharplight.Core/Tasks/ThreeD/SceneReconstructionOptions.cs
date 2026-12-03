namespace Sharplight.ThreeD;

/// <summary>Settings of multi-view reconstruction models (VGGT, <see cref="ISceneReconstructor"/>); <see langword="null"/> takes the model's default.</summary>
public sealed record SceneReconstructionOptions
{
    /// <summary>
    /// The share (0 to 100, a percentile) of the least confident pixels left out of the point cloud, over all views together (VGGT's demo default 50).
    /// 0 keeps every pixel.
    /// </summary>
    public float? ConfidencePercentile { get; init; }

    /// <summary>Which prediction the point cloud is built from (VGGT: the depth maps unprojected with the cameras, its demo default).</summary>
    public ReconstructionPointSource? PointSource { get; init; }

    /// <summary>How each view is fitted to the network's input size (VGGT: <see cref="ThreeD.ViewFit.Crop"/>).</summary>
    public ViewFit? ViewFit { get; init; }
}
