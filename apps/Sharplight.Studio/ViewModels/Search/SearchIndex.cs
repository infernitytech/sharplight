using System.Buffers;
using Sharplight.Llm.Embeddings;
using Sharplight.Studio.Services.Search;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>The encoded passages of a folder for the model that made them, with the fingerprints of the files they came from.</summary>
/// <param name="Folder">The indexed folder.</param>
/// <param name="ModelId">The embedding model (vectors of different models are not comparable).</param>
/// <param name="FileCount">How many documents were read.</param>
/// <param name="Chunks">The passages.</param>
internal sealed record SearchIndex(string Folder, string ModelId, int FileCount, IReadOnlyList<IndexedChunk> Chunks)
{
    private readonly Lazy<Bm25Index> _keywords = new(() => new Bm25Index([.. Chunks.Select(chunk => chunk.Text)]));
    private readonly Lazy<SparseInvertedIndex> _sparse = new(() => new SparseInvertedIndex([.. Chunks.Select(chunk => chunk.Sparse)]));

    /// <summary>The documents with their fingerprints, including those that could not be read.</summary>
    public IReadOnlyList<IndexedFile> Files { get; init; } = [];

    /// <summary>The passage length the index was cut with (a different setting means the documents are cut again).</summary>
    public int ChunkCharacters { get; init; }

    /// <summary>The passage overlap the index was cut with.</summary>
    public int OverlapCharacters { get; init; }

    /// <summary>What the passages store: dense embeddings, sparse vectors or token vectors.</summary>
    public IndexVectors Vectors { get; init; } = IndexVectors.Dense;

    /// <summary>Floats per token vector of a <see cref="IndexVectors.MultiVector"/> index (0 otherwise).</summary>
    public int TokenDimensions { get; init; }

    /// <summary>The <paramref name="count"/> passages closest to <paramref name="query"/>, best first.</summary>
    /// <param name="query">The query's embedding.</param>
    /// <param name="count">How many passages.</param>
    public IReadOnlyList<(IndexedChunk Chunk, float Score)> Nearest(float[] query, int count) => [.. Rank(query, count).Select(hit => (Chunks[hit.Index], hit.Score))];

    /// <summary>Positions in <see cref="Chunks"/> of the passages closest to <paramref name="query"/>, best first, with their cosine similarity.</summary>
    /// <param name="query">The query's embedding.</param>
    /// <param name="count">How many passages.</param>
    public IReadOnlyList<(int Index, float Score)> Rank(float[] query, int count)
    {
        var unit = Normalize(query);
        return [.. Enumerable.Range(0, Chunks.Count).Select(i => (Index: i, Score: Dot(unit, Chunks[i].Vector))).OrderByDescending(hit => hit.Score).Take(count)];
    }

    /// <summary>
    /// Positions in <see cref="Chunks"/> of the passages closest to the encoded question, best first: by cosine similarity (dense), by dot
    /// product through the inverted index (sparse; passages sharing no term are left out) or by MaxSim divided by the number of query
    /// vectors (late interaction, so the score is the mean best cosine per query vector).
    /// </summary>
    /// <param name="query">The question as the index's model encoded it.</param>
    /// <param name="count">How many passages.</param>
    /// <exception cref="ArgumentException">The encoding does not fit the index.</exception>
    public IReadOnlyList<(int Index, float Score)> Rank(SearchVector query, int count)
    {
        return Vectors switch
        {
            IndexVectors.Sparse => _sparse.Value.Search(query.Sparse ?? throw new ArgumentException("The index holds sparse vectors; the question has none.", nameof(query)), count),
            IndexVectors.MultiVector => RankLateInteraction(query.Tokens ?? throw new ArgumentException("The index holds token vectors; the question has none.", nameof(query)), count),
            _ => Rank(query.Dense, count),
        };
    }

    private List<(int Index, float Score)> RankLateInteraction(MultiVectorEmbedding query, int count)
    {
        if (query.Dimensions != TokenDimensions)
        {
            throw new ArgumentException($"The question has {query.Dimensions}-float token vectors, the index {TokenDimensions}.", nameof(query));
        }

        var scores = new float[Chunks.Count];
        Parallel.For(0, Chunks.Count, i => scores[i] = MaxSim(query, Chunks[i].Tokens, TokenDimensions) / Math.Max(1, query.Count));
        return [.. Enumerable.Range(0, Chunks.Count).Select(i => (Index: i, Score: scores[i])).OrderByDescending(hit => hit.Score).ThenBy(hit => hit.Index).Take(count)];
    }

    /// <summary>MaxSim (<see cref="LateInteraction.MaxSim"/>) of a question with a passage's stored 16-bit token vectors.</summary>
    /// <param name="query">The question's vectors.</param>
    /// <param name="tokens">The passage's vectors, row-major, or null.</param>
    /// <param name="dimensions">Floats per vector.</param>
    public static float MaxSim(MultiVectorEmbedding query, Half[]? tokens, int dimensions)
    {
        if (tokens is not { Length: > 0 })
        {
            return 0;
        }

        // A page image has about 130,000 values: pooled, as a search scores every passage.
        float[] values = ArrayPool<float>.Shared.Rent(tokens.Length);
        try
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                values[i] = (float)tokens[i];
            }

            return LateInteraction.MaxSim(query, new MultiVectorEmbedding(values.AsMemory(0, tokens.Length), dimensions));
        }
        finally
        {
            ArrayPool<float>.Shared.Return(values);
        }
    }

    /// <summary>Positions in <see cref="Chunks"/> of the passages that best match the words of <paramref name="query"/> (BM25), best first.</summary>
    /// <param name="query">The question.</param>
    /// <param name="count">How many passages.</param>
    public IReadOnlyList<(int Index, double Score)> Keyword(string query, int count) => _keywords.Value.Search(query, count);

    /// <summary>A copy of <paramref name="vector"/> of length 1 (the zero vector stays zero).</summary>
    /// <param name="vector">An embedding.</param>
    public static float[] Normalize(ReadOnlySpan<float> vector)
    {
        double sum = 0;
        foreach (float value in vector)
        {
            sum += (double)value * value;
        }

        float scale = sum > 0 ? (float)(1 / Math.Sqrt(sum)) : 0;
        var unit = new float[vector.Length];
        for (int i = 0; i < unit.Length; i++)
        {
            unit[i] = vector[i] * scale;
        }

        return unit;
    }

    /// <summary>The vectors of an embedding as 16-bit floats, row-major (how late-interaction indexes keep them).</summary>
    /// <param name="embedding">The token vectors.</param>
    public static Half[] ToHalf(MultiVectorEmbedding embedding)
    {
        var source = embedding.Values.Span;
        var values = new Half[source.Length];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (Half)source[i];
        }

        return values;
    }

    private static float Dot(float[] a, float[] b)
    {
        float sum = 0;
        int length = Math.Min(a.Length, b.Length);
        for (int i = 0; i < length; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }
}
