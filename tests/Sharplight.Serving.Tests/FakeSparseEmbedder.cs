using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>Deterministic sparse embedder: one token per character, weight = count of the character (vocabulary = char codes below 128).</summary>
internal sealed class FakeSparseEmbedder : ISparseEmbedder
{
    public TaskClientMetadata Metadata { get; } = new(ModelKinds.SparseEmbedding, "fake-splade", "fake");
    public int VocabularySize => 128;
    public int MaxSequenceLength => 16;
    public List<SparseEmbeddingOptions> Calls { get; } = [];

    public int[] Tokenize(string text, SparseEmbeddingOptions? options = null) => [.. text.Select(c => c % 128)];

    public string? TokenText(int index) => ((char)index).ToString();

    public Task<SparseEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, SparseEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        options ??= new SparseEmbeddingOptions();
        Calls.Add(options);
        var vectors = new List<SparseVector>();
        var counts = new List<int>();
        foreach (var text in texts)
        {
            var ids = Tokenize(text);
            if (ids.Length > MaxSequenceLength && !options.Truncate)
            {
                return Task.FromException<SparseEmbeddingResult>(new ArgumentException($"Input has {ids.Length} tokens; the model accepts at most {MaxSequenceLength}."));
            }

            var dense = new float[VocabularySize];
            foreach (int id in ids.Take(MaxSequenceLength))
            {
                dense[id] += 1;
            }

            vectors.Add(SparseVector.FromDense(dense, options.MaxEntries));
            counts.Add(Math.Min(ids.Length, MaxSequenceLength));
        }

        return Task.FromResult(new SparseEmbeddingResult(vectors, counts));
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
