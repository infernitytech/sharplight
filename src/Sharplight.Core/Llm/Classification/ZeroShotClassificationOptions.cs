namespace Sharplight.Llm.Classification;

/// <summary>Per-request settings of <see cref="IZeroShotTextClassifier"/>.</summary>
public sealed record ZeroShotClassificationOptions
{
    /// <summary>The transformers pipeline's default hypothesis.</summary>
    public const string DefaultHypothesisTemplate = "This example is {}.";

    /// <summary>The hypothesis each candidate label is put into; <c>{}</c> marks the label (default <see cref="DefaultHypothesisTemplate"/>).</summary>
    public string HypothesisTemplate { get; init; } = DefaultHypothesisTemplate;

    /// <summary>
    /// Score every candidate on its own (softmax of its contradiction and entailment logits) instead of the softmax of the entailment logits
    /// over the candidates (default false; a single candidate is always scored on its own).
    /// </summary>
    public bool MultiLabel { get; init; }

    /// <summary>Cut long texts (only the text, never the hypothesis) to <see cref="IZeroShotTextClassifier.MaxSequenceLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;
}
