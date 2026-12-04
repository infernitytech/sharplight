using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings;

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
/// using var docs = await colbert.EmbedAsync(["Paris is the capital of France.", "Berlin is the capital of Germany."]);
/// using var queries = await colbert.EmbedAsync(["capital of France"], new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query });
/// var query = queries.Embeddings[0];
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

    /// <summary>The model's tokenizer. <see cref="EmbedAsync"/> adds the marker and the special tokens (and the query expansion) around what it encodes.</summary>
    public ITokenizer Tokenizer { get; }

    /// <summary>Encodes queries or documents (<see cref="MultiVectorEmbeddingOptions.InputType"/>, batched); results are in input order.</summary>
    /// <param name="texts">The queries or documents.</param>
    /// <param name="options">Query or document and truncation, or <see langword="null"/> for documents with the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One multi-vector embedding per text and the token counts; the caller disposes the result (its embeddings own pooled buffers).</returns>
    public Task<MultiVectorEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default);
}
