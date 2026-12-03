namespace Sharplight.Embeddings;

/// <summary>Per-request options of <see cref="ITextEmbedder.EmbedAsync"/> and <see cref="ITextEmbedder.EmbedTokensAsync"/>.</summary>
public sealed record TextEmbeddingOptions
{
    /// <summary>
    /// Embed the texts as queries or documents: the model's prompt named "query" (or "document", else "passage") when it defines one, else its
    /// default prompt. Null = the model's default prompt. <see cref="Prompt"/> takes precedence.
    /// </summary>
    public EmbeddingInputType? InputType { get; init; }

    /// <summary>
    /// Name of one of the model's prompts (<see cref="ITextEmbedder.Prompts"/>, e.g. "classification" or "clustering"); null = the prompt of
    /// <see cref="InputType"/>. Literal text the model has no prompt for (e.g. "query: " for e5 models without prompts) belongs in the input.
    /// </summary>
    public string? Prompt { get; init; }

    /// <summary>Keep only the first n dimensions (Matryoshka models), re-normalized when the model normalizes. Null = all.</summary>
    public int? Dimensions { get; init; }

    /// <summary>Cut inputs longer than <see cref="ITextEmbedder.MaxSequenceLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;
}
