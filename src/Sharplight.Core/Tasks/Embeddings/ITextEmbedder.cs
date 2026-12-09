using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings;

/// <summary>
/// Text embeddings (kind <see cref="Models.ModelKinds.TextEmbedding"/>): texts in, one vector per text out. Encoder embedders (BERT
/// family: bge, e5, MiniLM, nomic-embed, XLM-R models) and decoder-based ones (Qwen3-Embedding: causal, last-token pooling); inputs are
/// tokenized, truncated, packed into batches and pooled and normalized as the model declares (pooling and normalization can be
/// overridden at load with <see cref="Models.AdapterOptions.EmbeddingPooling"/> and <see cref="Models.AdapterOptions.EmbeddingNormalize"/>).
/// Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddTextEmbedder(o => { o.ModelPath = "bge-small-en-v1.5.slm"; o.Devices = [slot]; });
/// var embedder = provider.GetRequiredService&lt;ITextEmbedder&gt;();
///
/// // A batch: one vector per text, in input order, plus token counts. The result owns a pooled block: dispose it.
/// using TextEmbeddingResult result = await embedder.EmbedAsync(["first text", "second text"]);
///
/// // Vector-DB ingestion: write the vectors straight into your own buffer (texts x Dimensions floats).
/// var block = new float[texts.Count * embedder.Dimensions];
/// IReadOnlyList&lt;int&gt; tokenCounts = await embedder.EmbedIntoAsync(texts, block);
///
/// // Asymmetric models encode queries with their "query" prompt.
/// using var query = await embedder.EmbedAsync(["what is a vector?"], new TextEmbeddingOptions { InputType = EmbeddingInputType.Query });
/// </code>
/// </example>
public interface ITextEmbedder : ITaskClient
{
    /// <summary>Length of the vectors (before an <see cref="TextEmbeddingOptions.Dimensions"/> cut; per token for pooling "none").</summary>
    public int Dimensions { get; }

    /// <summary>
    /// Longest input in tokens, including special tokens: the model's limit, lowered by <see cref="TaskLoadOptions.MaxSequenceLength"/> when set; not
    /// bounded by <see cref="TaskLoadOptions.MaxBatchTokens"/> (a longer input runs in a forward pass of its own, #2707).
    /// </summary>
    public int MaxSequenceLength { get; }

    /// <summary>Named prompts (e.g. "query", "document") selected by <see cref="TextEmbeddingOptions.InputType"/> or <see cref="TextEmbeddingOptions.Prompt"/>.</summary>
    public IReadOnlyDictionary<string, string> Prompts { get; }

    /// <summary>
    /// The model's tokenizer (e.g. to count tokens or to build the inputs of <see cref="EmbedTokensAsync"/>). <see cref="EmbedAsync"/> adds the
    /// prompt and the special tokens around what it encodes.
    /// </summary>
    public ITokenizer Tokenizer { get; }

    /// <summary>Embeds texts (batched); vectors are in input order.</summary>
    /// <param name="texts">The inputs.</param>
    /// <param name="options">Prompt, truncation and dimensions, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One vector per input and the token counts; the caller disposes the result (its vectors are views of a pooled block).</returns>
    public Task<TextEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, TextEmbeddingOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>Embeds pre-tokenized inputs as given (no prompt and no special tokens are added; truncated to <see cref="MaxSequenceLength"/>).</summary>
    /// <param name="tokens">The token ids of each input.</param>
    /// <param name="options">Truncation and dimensions (prompts do not apply), or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One vector per input and the token counts; the caller disposes the result.</returns>
    public Task<TextEmbeddingResult> EmbedTokensAsync(IReadOnlyList<IReadOnlyList<int>> tokens, TextEmbeddingOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Embeds texts (batched) into <paramref name="destination"/>: vector i fills floats <c>i * d</c> to <c>(i + 1) * d - 1</c>, where <c>d</c> is
    /// <see cref="TextEmbeddingOptions.Dimensions"/> or else <see cref="Dimensions"/>. For vector-DB ingestion and other callers that hold the
    /// memory themselves; the built-in embedder reads the model's output rows straight into it. Needs a pooled model (one vector per text).
    /// The default implementation copies from <see cref="EmbedAsync"/>.
    /// </summary>
    /// <param name="texts">The inputs.</param>
    /// <param name="destination">Exactly <c>texts.Count * d</c> floats; the caller owns it and must not touch it until the task completes.</param>
    /// <param name="options">Prompt, truncation and dimensions, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>The tokens the model processed per input text.</returns>
    /// <exception cref="ArgumentException"><paramref name="destination"/> has the wrong length.</exception>
    /// <exception cref="NotSupportedException">The model emits one vector per token (pooling "none").</exception>
    public async Task<IReadOnlyList<int>> EmbedIntoAsync(IReadOnlyList<string> texts, Memory<float> destination, TextEmbeddingOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        int d = options?.Dimensions ?? Dimensions;
        if (destination.Length != (long)texts.Count * d)
        {
            throw new ArgumentException($"The destination holds {destination.Length} floats; {texts.Count} vectors of {d} take {(long)texts.Count * d}.", nameof(destination));
        }

        using var result = await EmbedAsync(texts, options, cancellationToken).ConfigureAwait(false);
        for (int i = 0; i < result.Embeddings.Count; i++)
        {
            var row = result.Embeddings[i];
            if (row.Length != d)
            {
                throw new NotSupportedException($"Embedding {i} has {row.Length} floats, not one {d}-float vector (pooling \"none\"?).");
            }

            row.CopyTo(destination.Slice(i * d, d));
        }

        return result.TokenCounts;
    }
}
