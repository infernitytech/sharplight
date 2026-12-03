namespace Sharplight.ThreeD;

/// <summary>
/// Names shared by multi-view reconstruction adapters (VGGT) and <see cref="MultiViewReconstructionClient"/>: one graph over all views, built for a fixed
/// view count and image size (the adapter dimensions <see cref="ViewsDimension"/>, <see cref="HeightDimension"/>, <see cref="WidthDimension"/>).
/// </summary>
internal static class ReconstructionGraphs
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

    /// <summary>
    /// The tracking graph (VGGT's track head, when the model has it): one refinement step of the update transformer over N query points in S views. Rows are
    /// point-major (row = point · S + view). Inputs <see cref="TrackCorrelationsInput"/>, <see cref="TrackFlowsInput"/>, <see cref="TrackStateInput"/>,
    /// <see cref="TrackPositionsInput"/>; outputs <see cref="TrackDeltaOutput"/>, <see cref="TrackStateOutput"/>, <see cref="TrackVisibilityOutput"/>,
    /// <see cref="TrackConfidenceOutput"/>. Built for the adapter dimensions <see cref="ViewsDimension"/> and <see cref="QueriesDimension"/>.
    /// </summary>
    public const string TrackUpdate = "track_update";

    /// <summary>Output [views, (H/2) · (W/2), C] of <see cref="Reconstruct"/> built with <see cref="TrackingDimension"/> 1: the track head's feature maps
    /// after the tracker's layer norm, channels last.</summary>
    public const string TrackFeaturesOutput = "track_features";

    /// <summary>Input [N · S, levels · (2r + 1)²]: the sampled correlation pyramid of every track row.</summary>
    public const string TrackCorrelationsInput = "track_correlations";

    /// <summary>Input [N · S, C + 4]: the sine / cosine embedding of each row's motion from view 0 and the motion divided by 518 (twice).</summary>
    public const string TrackFlowsInput = "track_flows";

    /// <summary>Input [N · S, C]: the track features of every row.</summary>
    public const string TrackStateInput = "track_state";

    /// <summary>Input [N · S, 3 C + 4]: the 2-D sine / cosine position embedding of each point's query position (the same for all its views).</summary>
    public const string TrackPositionsInput = "track_positions";

    /// <summary>Output [N · S, 2]: the coordinate update of every row (feature-map pixels).</summary>
    public const string TrackDeltaOutput = "track_delta";

    /// <summary>Output [N · S, C]: the updated track features.</summary>
    public const string TrackStateOutput = "track_state_out";

    /// <summary>Output [N · S, 1]: the visibility logit of the updated features.</summary>
    public const string TrackVisibilityOutput = "track_visibility";

    /// <summary>Output [N · S, 1]: the confidence logit of the updated features.</summary>
    public const string TrackConfidenceOutput = "track_confidence";

    /// <summary>Adapter dimension: the number of views.</summary>
    public const string ViewsDimension = "views";

    /// <summary>Adapter dimension: the image height in pixels (a multiple of the patch size).</summary>
    public const string HeightDimension = "height";

    /// <summary>Adapter dimension: the image width in pixels (a multiple of the patch size).</summary>
    public const string WidthDimension = "width";

    /// <summary>Adapter dimension: 1 adds <see cref="TrackFeaturesOutput"/> to <see cref="Reconstruct"/> (0 or absent: no track features).</summary>
    public const string TrackingDimension = "tracking";

    /// <summary>Adapter dimension: the number of query points <see cref="TrackUpdate"/> is built for.</summary>
    public const string QueriesDimension = "queries";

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

    /// <summary>Encoder config key: the tracker's refinement iterations; absent or 0 when the model has no tracking head.</summary>
    public const string TrackIterationsKey = "trackIterations";

    /// <summary>Encoder config key: the track feature maps' stride in image pixels (2).</summary>
    public const string TrackStrideKey = "trackStride";

    /// <summary>Encoder config key: the track features' channels C (128).</summary>
    public const string TrackChannelsKey = "trackChannels";

    /// <summary>Encoder config key: the correlation pyramid's levels (7).</summary>
    public const string TrackLevelsKey = "trackLevels";

    /// <summary>Encoder config key: the correlation window's radius r (4).</summary>
    public const string TrackRadiusKey = "trackRadius";

    /// <summary>Encoder config key: the most query points one request may have.</summary>
    public const string MaxTrackQueriesKey = "maxTrackQueries";
}
