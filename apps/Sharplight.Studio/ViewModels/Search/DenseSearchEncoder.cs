using Sharplight.Embeddings;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>A text embedding model for an index: one normalized embedding per passage, with the model's document and query prompts.</summary>
/// <param name="embedder">The embedding model.</param>
/// <param name="documentPrompt">The prompt for passages, or null for the model's document prompt (<see cref="EmbeddingInputType.Document"/>).</param>
/// <param name="queryPrompt">The prompt for questions, or null for the model's query prompt (<see cref="EmbeddingInputType.Query"/>).</param>
internal sealed class DenseSearchEncoder(ITextEmbedder embedder, string? documentPrompt, string? queryPrompt) : ISearchEncoder
{
    /// <summary>An encoder with the embedder's own document and query prompts where it has them.</summary>
    /// <param name="embedder">The embedding model.</param>
    public static DenseSearchEncoder For(ITextEmbedder embedder) => new(embedder, null, null);

    /// <inheritdoc/>
    public IndexVectors Vectors => IndexVectors.Dense;

    /// <inheritdoc/>
    public int Dimensions => embedder.Dimensions;

    /// <inheritdoc/>
    public async Task<IReadOnlyList<SearchVector>> EncodeDocumentsAsync(IReadOnlyList<string> passages, CancellationToken cancellationToken)
    {
        using var result = await embedder.EmbedAsync(passages, new TextEmbeddingOptions { InputType = EmbeddingInputType.Document, Prompt = documentPrompt }, cancellationToken).ConfigureAwait(false);
        return [.. result.Embeddings.Select(vector => new SearchVector(SearchIndex.Normalize(vector.Span)))];
    }

    /// <inheritdoc/>
    public async Task<SearchVector> EncodeQueryAsync(string query, CancellationToken cancellationToken)
    {
        using var result = await embedder.EmbedAsync([query], new TextEmbeddingOptions { InputType = EmbeddingInputType.Query, Prompt = queryPrompt }, cancellationToken).ConfigureAwait(false);
        return new SearchVector(SearchIndex.Normalize(result.Embeddings[0].Span));
    }
}
