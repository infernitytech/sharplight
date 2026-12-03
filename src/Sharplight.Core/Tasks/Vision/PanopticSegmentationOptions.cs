namespace Sharplight.Vision;

/// <summary>Per-request settings of <see cref="IUniversalSegmenter.SegmentPanopticAsync"/> (transformers' <c>post_process_panoptic_segmentation</c> arguments).</summary>
public sealed record PanopticSegmentationOptions
{
    /// <summary>Queries whose best class probability is not above this are dropped (<c>threshold</c>). <see langword="null"/> for the default (0.5).</summary>
    public float? ScoreThreshold { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="ScoreThreshold"/> resolves to.</summary>
    internal const float DefaultScoreThreshold = 0.5f;

    /// <summary>A query's own mask is where its mask probability times its score is at least this (<c>mask_threshold</c>). <see langword="null"/> for the default (0.5).</summary>
    public float? MaskThreshold { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="MaskThreshold"/> resolves to.</summary>
    internal const float DefaultMaskThreshold = 0.5f;

    /// <summary>
    /// A segment is kept only when the pixels it wins exceed this share of its own mask (<c>overlap_mask_area_threshold</c>): queries mostly covered by better
    /// ones disappear.
    /// <see langword="null"/> for the default (0.8).
    /// </summary>
    public float? OverlapThreshold { get; init; }

    /// <summary>The value a <see langword="null"/> <see cref="OverlapThreshold"/> resolves to.</summary>
    internal const float DefaultOverlapThreshold = 0.8f;

    /// <summary>Class indices whose segments are merged into one per class (<c>label_ids_to_fuse</c>, usually the "stuff" classes); empty: none are.</summary>
    public IReadOnlyCollection<int> FuseClasses { get; init; } = [];

    /// <summary>Whether the segment map has the size of the input image (default) or the model's input size.</summary>
    public bool ResizeToInput { get; init; } = true;
}
