using Sharplight.Tasks;

namespace Sharplight.Llm.Embeddings;

/// <summary>
/// Late-interaction embeddings (kind <see cref="Models.ModelKinds.MultiVectorEmbedding"/>): ColBERT-style models keep one L2-normalized vector
/// per token, and a document is scored against a query by MaxSim (<see cref="LateInteraction.MaxSim"/>: for every query vector the best dot
/// product among the document's vectors, summed). Queries and documents are encoded differently: each gets its marker token after the
/// classifier token, queries are padded with [MASK] tokens to <see cref="QueryLength"/> when the model expands queries, and document
/// vectors of punctuation (the model's skiplist) are dropped. Stanford ColBERT checkpoints (colbertv2.0, answerai-colbert) and PyLate models
/// (GTE-ModernColBERT) load from Hugging Face folders. The client also implements <see cref="ITextReranker"/> (MaxSim scores).
/// Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddMultiVectorEmbedder(o => { o.ModelPath = "colbertv2.0"; o.Devices = [slot]; });
/// var colbert = provider.GetRequiredService&lt;IMultiVectorEmbedder&gt;();
/// var docs = await colbert.EmbedDocumentsAsync(["Paris is the capital of France.", "Berlin is the capital of Germany."]);
/// var query = (await colbert.EmbedQueriesAsync(["capital of France"])).Embeddings[0];
/// float best = docs.Embeddings.Max(d => LateInteraction.MaxSim(query, d));
/// </code>
/// </example>
public interface IMultiVectorEmbedder : ITaskClient
{
    /// <summary>Length of each token vector.</summary>
    public int Dimensions { get; }

    /// <summary>Longest query in tokens (markers and special tokens included); expanded queries always have this many vectors.</summary>
    public int QueryLength { get; }

    /// <summary>Longest document in tokens (markers and special tokens included).</summary>
    public int DocumentLength { get; }

    /// <summary>Token ids of one input as the model sees it (marker, special tokens, truncation, query expansion). Runs on the calling thread.</summary>
    /// <param name="text">The input text.</param>
    /// <param name="query">True for a query, false for a document.</param>
    /// <param name="options">Truncation, or <see langword="null"/> for the defaults.</param>
    /// <returns>The token ids.</returns>
    public int[] Tokenize(string text, bool query, MultiVectorEmbeddingOptions? options = null);

    /// <summary>Encodes queries (batched); results are in input order.</summary>
    /// <param name="queries">The queries.</param>
    /// <param name="options">Truncation, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One multi-vector embedding per query and the token counts.</returns>
    public Task<MultiVectorEmbeddingResult> EmbedQueriesAsync(IReadOnlyList<string> queries, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>Encodes documents (batched); results are in input order.</summary>
    /// <param name="documents">The documents.</param>
    /// <param name="options">Truncation, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One multi-vector embedding per document and the token counts.</returns>
    public Task<MultiVectorEmbeddingResult> EmbedDocumentsAsync(IReadOnlyList<string> documents, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default);
}
