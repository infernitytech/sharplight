namespace Sharplight.Vision;

/// <summary>Per-request settings of <see cref="IObjectDetector"/>.</summary>
public sealed record ObjectDetectionOptions
{
    /// <summary>Objects scoring below this are dropped. <see langword="null"/> for the default (0.5).</summary>
    public float? ScoreThreshold { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="ScoreThreshold"/> resolves to.</summary>
    internal const float DefaultScoreThreshold = 0.5f;

    /// <summary>At most this many objects are returned (best first); 0 for no limit. <see langword="null"/> for the default (100).</summary>
    public int? MaxDetections { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="MaxDetections"/> resolves to.</summary>
    internal const int DefaultMaxDetections = 100;

    /// <summary>
    /// Non-maximum suppression threshold (intersection over union), or <see langword="null"/> for the model's default: none for set-based detectors (DETR,
    /// RT-DETR), 0.7 for dense detectors (YOLO) that emit overlapping boxes.
    /// </summary>
    public float? NmsIouThreshold { get; init; }

    /// <summary>Whether suppression also removes overlapping boxes of other classes.</summary>
    public bool ClassAgnosticNms { get; init; }

    /// <summary>
    /// Whether the objects of models that predict masks carry them (<see cref="DetectedObject.Mask"/>, at the size of the image: one bool per pixel). Turn it off when only
    /// the boxes are needed (page-sized masks of many objects are large).
    /// </summary>
    public bool IncludeMasks { get; init; } = true;
}
