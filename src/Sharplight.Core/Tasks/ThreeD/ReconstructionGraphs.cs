namespace Sharplight.ThreeD;

/// <summary>
/// Names shared by multi-view reconstruction adapters (VGGT) and <see cref="MultiViewReconstructionClient"/>: one graph over all views, built for a fixed
/// view count and image size (the adapter dimensions <see cref="ViewsDimension"/>, <see cref="HeightDimension"/>, <see cref="WidthDimension"/>).
/// </summary>
public static class ReconstructionGraphs
{
    /// <summary>The graph: normalized patches of every view in, camera encodings and the dense heads' raw outputs out.</summary>
    public const string Reconstruct = "reconstruct";

    /// <summary>Input [views · (H/p) · (W/p), 3 · p²]: per view, the patches row-major, each (channel, row, column) with the ImageNet normalization applied.</summary>
    public const string PatchesInput = "patches";

    /// <summary>Output [views, 9]: the camera head's last iteration before its activation (translation, quaternion xyzw, field of view h / w).</summary>
    public const string PoseOutput = "pose_encoding";

    /// <summary>Output [views, 2, H, W]: the depth head before its activation (log depth, confidence logit).</summary>
    public const string DepthOutput = "depth";

    /// <summary>Output [views, 4, H, W]: the point head before its activation (x, y, z in the inverse-log form, confidence logit).</summary>
    public const string PointsOutput = "points";

    /// <summary>Adapter dimension: the number of views.</summary>
    public const string ViewsDimension = "views";

    /// <summary>Adapter dimension: the image height in pixels (a multiple of the patch size).</summary>
    public const string HeightDimension = "height";

    /// <summary>Adapter dimension: the image width in pixels (a multiple of the patch size).</summary>
    public const string WidthDimension = "width";

    /// <summary>Feature-extractor config key: the patch size.</summary>
    public const string PatchSizeKey = "patchSize";

    /// <summary>Feature-extractor config key: the side the images are fitted to (518 for VGGT).</summary>
    public const string ImageSizeKey = "imageSize";

    /// <summary>Encoder config key: the view count the stored graph is built for.</summary>
    public const string ViewsKey = "views";

    /// <summary>Encoder config key: the image height the stored graph is built for.</summary>
    public const string HeightKey = "height";

    /// <summary>Encoder config key: the image width the stored graph is built for.</summary>
    public const string WidthKey = "width";

    /// <summary>Encoder config key: the most views a request may have.</summary>
    public const string MaxViewsKey = "maxViews";
}
