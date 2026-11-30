using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Deterministic late-interaction embedder: one 4-float one-hot vector per character (bucket = char code mod 4); queries get a leading
/// marker vector [1, 1, 1, 1] / 2. Also a MaxSim <see cref="ITextReranker"/>, like the built-in ColBERT client.
/// </summary>
internal sealed class FakeMultiVectorEmbedder : IMultiVectorEmbedder, ITextReranker
{
    public TaskClientMetadata Metadata { get; } = new(ModelKinds.MultiVectorEmbedding, "fake-colbert", "fake");
    public int Dimensions => 4;
    public int QueryLength => 8;
    public int DocumentLength => 12;
    public List<(bool Query, MultiVectorEmbeddingOptions Options)> Calls { get; } = [];
    public int MaxSequenceLength => DocumentLength;

    public int[] Tokenize(string text, bool query, MultiVectorEmbeddingOptions? options = null)
        => [.. (query ? [-1] : Array.Empty<int>()).Concat(text.Select(c => (int)c)).Take(query ? QueryLength : DocumentLength)];

    public Task<MultiVectorEmbeddingResult> EmbedQueriesAsync(IReadOnlyList<string> queries, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => Embed(queries, true, options);

    public Task<MultiVectorEmbeddingResult> EmbedDocumentsAsync(IReadOnlyList<string> documents, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => Embed(documents, false, options);

    public async Task<TextRerankingResult> RerankAsync(string query, IReadOnlyList<string> documents, TextRerankingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var q = (await EmbedQueriesAsync([query], cancellationToken: cancellationToken)).Embeddings[0];
        var d = await EmbedDocumentsAsync(documents, cancellationToken: cancellationToken);
        var scores = d.Embeddings.Select(e => LateInteraction.MaxSim(q, e)).ToArray();
        return new TextRerankingResult(scores, scores, d.TokenCounts);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }

    private Task<MultiVectorEmbeddingResult> Embed(IReadOnlyList<string> texts, bool query, MultiVectorEmbeddingOptions? options)
    {
        options ??= new MultiVectorEmbeddingOptions();
        Calls.Add((query, options));
        int limit = query ? QueryLength : DocumentLength;
        var embeddings = new List<MultiVectorEmbedding>();
        foreach (var text in texts)
        {
            if (text.Length + (query ? 1 : 0) > limit && !options.Truncate)
            {
                return Task.FromException<MultiVectorEmbeddingResult>(new ArgumentException($"Input has {text.Length} tokens; the model accepts at most {limit}."));
            }

            var ids = Tokenize(text, query, options);
            var values = new float[ids.Length * Dimensions];
            for (int i = 0; i < ids.Length; i++)
            {
                if (ids[i] < 0)
                {
                    values.AsSpan(i * Dimensions, Dimensions).Fill(0.5f);
                }
                else
                {
                    values[(i * Dimensions) + (ids[i] % Dimensions)] = 1;
                }
            }

            embeddings.Add(new MultiVectorEmbedding(values, Dimensions, ids));
        }

        return Task.FromResult(new MultiVectorEmbeddingResult(embeddings, [.. embeddings.Select(e => e.Count)]));
    }
}
