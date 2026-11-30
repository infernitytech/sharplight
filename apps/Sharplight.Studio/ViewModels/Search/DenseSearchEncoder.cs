using Sharplight.Llm.Embeddings;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>A text embedding model for an index: one normalized embedding per passage, with the model's document and query prompts.</summary>
/// <param name="embedder">The embedding model.</param>
/// <param name="documentPrompt">The prompt for passages, or null.</param>
/// <param name="queryPrompt">The prompt for questions, or null.</param>
internal sealed class DenseSearchEncoder(ITextEmbedder embedder, string? documentPrompt, string? queryPrompt) : ISearchEncoder
{
    /// <summary>An encoder with the embedder's own <c>document</c> and <c>query</c> prompts where it has them.</summary>
    /// <param name="embedder">The embedding model.</param>
    public static DenseSearchEncoder For(ITextEmbedder embedder)
        => new(embedder, embedder.Prompts.ContainsKey("document") ? "document" : null, embedder.Prompts.ContainsKey("query") ? "query" : null);

    /// <inheritdoc/>
    public IndexVectors Vectors => IndexVectors.Dense;

    /// <inheritdoc/>
    public int Dimensions => embedder.Dimensions;

    /// <inheritdoc/>
    public async Task<IReadOnlyList<SearchVector>> EncodeDocumentsAsync(IReadOnlyList<string> passages, CancellationToken cancellationToken)
    {
        var result = await embedder.EmbedAsync(passages, new TextEmbeddingOptions { Prompt = documentPrompt }, cancellationToken).ConfigureAwait(false);
        return [.. result.Vectors.Select(vector => new SearchVector(SearchIndex.Normalize(vector.Span)))];
    }

    /// <inheritdoc/>
    public async Task<SearchVector> EncodeQueryAsync(string query, CancellationToken cancellationToken)
    {
        var result = await embedder.EmbedAsync([query], new TextEmbeddingOptions { Prompt = queryPrompt }, cancellationToken).ConfigureAwait(false);
        return new SearchVector(SearchIndex.Normalize(result.Vectors[0].Span));
    }
}
