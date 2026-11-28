using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A SPLADE stand-in: the vocabulary is the topic words, a text weights each topic by how often it occurs, and "kitten" expands to "cat"
/// (as SPLADE adds related terms). Inputs are words; a text longer than <see cref="MaxSequenceLength"/> words is truncated.
/// </summary>
internal sealed class FakeSparseEmbedder : ISparseEmbedder
{
    private static readonly string[] s_topics = ["cat", "dog", "ship", "engine", "tax", "volcano"];

    public TaskClientMetadata Metadata { get; } = new(ModelKinds.SparseEmbedding, "fake-sparse-embedder", "fake");

    public int VocabularySize => s_topics.Length;

    public int MaxSequenceLength { get; init; } = 512;

    /// <summary>Every text embedded so far.</summary>
    public List<string> Texts { get; } = [];

    public int[] Tokenize(string text, SparseEmbeddingOptions? options = null) => [.. Words(text).Take(MaxSequenceLength).Select(word => word.Length)];

    public string? TokenText(int index) => index >= 0 && index < s_topics.Length ? s_topics[index] : null;

    public Task<SparseEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, SparseEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        Texts.AddRange(texts);
        var vectors = texts.Select(text =>
        {
            var words = Words(text).Take(MaxSequenceLength).ToList();
            var dense = new float[s_topics.Length];
            foreach (string word in words)
            {
                int topic = Array.FindIndex(s_topics, t => word.StartsWith(t, StringComparison.OrdinalIgnoreCase));
                if (topic >= 0)
                {
                    dense[topic] += 1;
                }
                else if (word.Equals("kitten", StringComparison.OrdinalIgnoreCase))
                {
                    dense[0] += 0.5f;
                }
            }

            return SparseVector.FromDense(dense);
        }).ToList();
        return Task.FromResult(new SparseEmbeddingResult(vectors, [.. texts.Select(text => Words(text).Count())]));
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }

    private static IEnumerable<string> Words(string text) => text.Split([' ', '\n', '\t', '.', ',', '?'], StringSplitOptions.RemoveEmptyEntries);
}
