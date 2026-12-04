namespace Sharplight.Scoring;

/// <summary>What the span scoring head makes of a <see cref="PromptSegment"/>.</summary>
public enum PromptSegmentRole
{
    /// <summary>Plain prompt text, not read as a span.</summary>
    Text,
    /// <summary>The text of a question: options that follow belong to it.</summary>
    Question,
    /// <summary>The text of an option of the last question before it.</summary>
    Option,
    /// <summary>
    /// The model's media markers (Clef: <c>&lt;|vision_start|&gt;&lt;|image_pad|&gt;&lt;|vision_end|&gt;</c> per image): not read as a span, and
    /// special-token text is always parsed (whatever <see cref="SpanScoringOptions.ParseSpecialTokens"/> says), so each image placeholder takes
    /// the next image of <see cref="ISpanScorer.ScoreWithImagesAsync"/>.
    /// </summary>
    Media,
}
