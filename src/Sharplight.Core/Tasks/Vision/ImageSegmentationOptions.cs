namespace Sharplight.Vision;

/// <summary>Per-request settings of <see cref="IPromptableSegmenter"/>.</summary>
public sealed record ImageSegmentationOptions
{
    /// <summary>
    /// Whether every candidate mask of the model is returned (an ambiguous prompt such as one point has several valid answers: part, object, group);
    /// otherwise only the best one (the single-mask candidate when it is stable, else the candidate with the highest predicted IoU).
    /// </summary>
    public bool MultipleMasks { get; init; } = true;
}
