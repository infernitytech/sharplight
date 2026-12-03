using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A ColBERT stand-in: one unit vector per word (a topic's axis, or the "other" axis), so MaxSim counts the question's topics a passage
/// contains. Documents longer than <see cref="DocumentLength"/> tokens (words plus two special tokens) are truncated; it reranks by MaxSim.
/// </summary>
internal sealed class FakeMultiVectorEmbedder : IMultiVectorEmbedder, ITextReranker
{
    private static readonly string[] s_topics = ["cat", "dog", "ship", "engine", "tax", "volcano"];

    public TaskClientMetadata Metadata { get; } = new(ModelKinds.MultiVectorEmbedding, "fake-colbert", "fake");

    public int Dimensions => s_topics.Length + 1;

    public int QueryLength => 32;

    public int DocumentLength { get; init; } = 180;

    public int MaxSequenceLength => DocumentLength;

    /// <summary>Every document embedded so far.</summary>
    public List<string> Documents { get; } = [];

    /// <summary>Queries reranked so far.</summary>
    public List<string> Reranked { get; } = [];

    public ITokenizer Tokenizer { get; } = new FakeWordTokenizer();

    public Task<MultiVectorEmbeddingResult> EmbedAsync(IReadOnlyList<string> documents, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        if (options?.InputType == EmbeddingInputType.Query)
        {
            return Task.FromResult(new MultiVectorEmbeddingResult([.. documents.Select(query => Embed(query, QueryLength - 2))], [.. documents.Select(_ => QueryLength)]));
        }

        Documents.AddRange(documents);
        return Task.FromResult(new MultiVectorEmbeddingResult([.. documents.Select(document => Embed(document, DocumentLength - 2))], [.. documents.Select(document => Words(document).Count())]));
    }

    public async Task<TextRerankingResult> RerankAsync(string query, IReadOnlyList<string> documents, TextRerankingOptions? options = null, CancellationToken cancellationToken = default)
    {
        Reranked.Add(query);
        var q = (await EmbedAsync([query], new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query }, cancellationToken)).Embeddings[0];
        var scores = documents.Select(document => LateInteraction.MaxSim(q, Embed(document, DocumentLength - 2))).ToArray();
        return new TextRerankingResult(scores, scores, [.. documents.Select(document => Words(document).Count())]);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }

    private MultiVectorEmbedding Embed(string text, int words)
    {
        var list = Words(text).Take(words).ToList();
        var values = new float[list.Count * Dimensions];
        for (int i = 0; i < list.Count; i++)
        {
            int topic = Array.FindIndex(s_topics, t => list[i].StartsWith(t, StringComparison.OrdinalIgnoreCase));
            values[i * Dimensions + (topic >= 0 ? topic : s_topics.Length)] = 1;
        }

        return new MultiVectorEmbedding(values, Dimensions);
    }

    private static IEnumerable<string> Words(string text) => text.Split([' ', '\n', '\t', '.', ',', '?'], StringSplitOptions.RemoveEmptyEntries);
}
