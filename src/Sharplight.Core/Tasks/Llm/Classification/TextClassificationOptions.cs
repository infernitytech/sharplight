namespace Sharplight.Llm.Classification;

/// <summary>Per-request settings of <see cref="ITextClassifier"/>.</summary>
public sealed record TextClassificationOptions
{
    /// <summary>How many of the best labels to return; 0 (default) returns every label.</summary>
    public int TopK { get; init; }

    /// <summary>How logits become scores (default: the model's own).</summary>
    public ClassifierScoring Scoring { get; init; } = ClassifierScoring.Auto;

    /// <summary>Cut inputs longer than <see cref="ITextClassifier.MaxSequenceLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;
}
