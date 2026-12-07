namespace Sharplight.Embeddings;

/// <summary>Per-request options of <see cref="ITextReranker.RerankAsync"/>.</summary>
public sealed record TextRerankingOptions
{
    /// <summary>Task instruction of decoder (yes / no) rerankers such as Qwen3-Reranker; null = the model's, else a web-search instruction.</summary>
    public string? Instruction { get; init; }
    /// <summary>Cut pairs longer than <see cref="ITextReranker.MaxSequenceLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;

    /// <summary>
    /// Cut each document to at most this many tokens before it is paired with the query, or null (default) for no cap beyond
    /// <see cref="ITextReranker.MaxSequenceLength"/>. A reranker's cost grows with every pair's length (attention with its square), so a cap keeps a few
    /// long candidates (tables, whole sections) from dominating a call; the start of a passage usually carries what decides its relevance. Text-pair
    /// rerankers (cross-encoders, yes / no decoders such as Qwen3-Reranker) honour it; late-interaction rerankers ignore it.
    /// </summary>
    public int? MaxDocumentTokens { get; init; }
}
