namespace Sharplight.Scoring;

/// <summary>Per-request options of <see cref="ISpanScorer.ScoreAsync"/>.</summary>
public sealed record SpanScoringOptions
{
    /// <summary>
    /// Whether special-token text (e.g. <c>&lt;|im_start|&gt;</c>) in the segments becomes the special token, as Hugging Face tokenizers do by
    /// default and the reference encoders of decision models expect (the default). Set it to false for untrusted text.
    /// </summary>
    public bool ParseSpecialTokens { get; init; } = true;
}
