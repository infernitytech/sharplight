using Sharplight.Tasks;

namespace Sharplight.Llm.Embeddings;

/// <summary>
/// Learned sparse embeddings (kind <see cref="Models.ModelKinds.SparseEmbedding"/>): SPLADE-style models weight every vocabulary entry by the
/// masked-LM logits of the text's tokens (log(1 + relu(x)), max over the tokens), so a text becomes a few hundred weighted terms — the
/// expansion included — that an inverted index or <see cref="SparseVector.Dot"/> scores. sentence-transformers SparseEncoder folders
/// (BERT / DistilBERT / RoBERTa / ModernBERT masked-LM + SpladePooling: naver/splade-cocondenser-*, prithivida/Splade_PP_en_v1, the
/// OpenSearch doc-only Routers, granite-embedding-30m-sparse, Linkup SparseUp) load from Hugging Face. Asymmetric models encode queries
/// differently: pass <see cref="SparseEmbeddingOptions.Query"/>.
/// Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddSparseEmbedder(o => { o.ModelPath = "splade-cocondenser-ensembledistil"; o.Devices = [slot]; });
/// var splade = provider.GetRequiredService&lt;ISparseEmbedder&gt;();
/// var r = await splade.EmbedAsync(["what is the capital of France?", "Paris is the capital of France."]);
/// float score = r.Vectors[0].Dot(r.Vectors[1]);
/// string terms = string.Join(", ", r.Vectors[0].Top(10).Select(t => $"{splade.TokenText(t.Index)}={t.Weight:F2}"));
/// </code>
/// </example>
public interface ISparseEmbedder : ITaskClient
{
    /// <summary>Number of vocabulary entries (the length of the dense form of a vector).</summary>
    public int VocabularySize { get; }

    /// <summary>Longest input in tokens, including special tokens.</summary>
    public int MaxSequenceLength { get; }

    /// <summary>Token ids of one input as the model sees it (special tokens, truncation). Runs on the calling thread.</summary>
    /// <param name="text">The input text.</param>
    /// <param name="options">Truncation, or <see langword="null"/> for the defaults.</param>
    /// <returns>The token ids.</returns>
    public int[] Tokenize(string text, SparseEmbeddingOptions? options = null);

    /// <summary>The text of vocabulary entry <paramref name="index"/> (to show a vector's terms), or <see langword="null"/>.</summary>
    /// <param name="index">The entry.</param>
    /// <returns>The token text.</returns>
    public string? TokenText(int index);

    /// <summary>Embeds texts (batched); vectors are in input order.</summary>
    /// <param name="texts">The inputs.</param>
    /// <param name="options">Truncation and pruning, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One sparse vector per input and the token counts.</returns>
    public Task<SparseEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, SparseEmbeddingOptions? options = null, CancellationToken cancellationToken = default);
}
