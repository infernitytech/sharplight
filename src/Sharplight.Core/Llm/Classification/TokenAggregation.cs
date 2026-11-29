namespace Sharplight.Llm.Classification;

/// <summary>
/// How a token classifier's per-token labels are merged (the transformers token-classification pipeline's <c>aggregation_strategy</c>).
/// Words are whitespace-separated runs; with WordPiece a <c>##</c> piece continues the word before it.
/// </summary>
public enum TokenAggregation
{
    /// <summary>One entity per token with its own label (B-PER, I-PER, ...).</summary>
    None,

    /// <summary>Adjacent tokens with the same entity type are grouped (a B- tag starts a new entity); the score is the mean of the tokens' scores.</summary>
    Simple,

    /// <summary>Every word takes the label of its first token, then words are grouped as in <see cref="Simple"/>.</summary>
    First,

    /// <summary>Every word takes the label of its tokens' averaged scores, then words are grouped as in <see cref="Simple"/>.</summary>
    Average,

    /// <summary>Every word takes the label of its most confident token, then words are grouped as in <see cref="Simple"/>.</summary>
    Max,
}
