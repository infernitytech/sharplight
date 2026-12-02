namespace Sharplight.Llm.Classification;

/// <summary>Per-request settings of <see cref="IEntityExtractor"/> (the defaults are those of GLiNER's <c>predict_entities</c>).</summary>
public sealed record EntityExtractionOptions
{
    /// <summary>Spans whose probability is not above this are dropped (default 0.5).</summary>
    public float Threshold { get; init; } = 0.5f;

    /// <summary>
    /// True (default): flat entities, no two kept spans overlap. False: nested entities, a span may lie inside a kept one but not partly
    /// overlap it.
    /// </summary>
    public bool Flat { get; init; } = true;

    /// <summary>Whether the same span may be kept with several types (default false).</summary>
    public bool MultiLabel { get; init; }
}
