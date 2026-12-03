using Sharplight.Embeddings;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>
/// A SPLADE model for an index: one sparse vector over the vocabulary per passage. A passage longer than the model's input is encoded in
/// pieces and their weights merged by maximum (as the model pools its tokens), so the whole passage counts.
/// </summary>
/// <param name="embedder">The sparse model.</param>
internal sealed class SparseSearchEncoder(ISparseEmbedder embedder) : ISearchEncoder
{
    /// <inheritdoc/>
    public IndexVectors Vectors => IndexVectors.Sparse;

    /// <inheritdoc/>
    public int Dimensions => 0;

    /// <inheritdoc/>
    public async Task<IReadOnlyList<SearchVector>> EncodeDocumentsAsync(IReadOnlyList<string> passages, CancellationToken cancellationToken)
    {
        var pieces = passages.Select(passage => LongTextSplitter.Split(passage, text => embedder.Tokenizer.Encode(text).Length, embedder.MaxSequenceLength)).ToList();
        var result = await embedder.EmbedAsync([.. pieces.SelectMany(piece => piece)], cancellationToken: cancellationToken).ConfigureAwait(false);
        var vectors = new List<SearchVector>(passages.Count);
        int next = 0;
        foreach (var piece in pieces)
        {
            vectors.Add(new SearchVector([], Max(result.Embeddings.Skip(next).Take(piece.Count).ToList())));
            next += piece.Count;
        }

        return vectors;
    }

    /// <inheritdoc/>
    public async Task<SearchVector> EncodeQueryAsync(string query, CancellationToken cancellationToken)
    {
        var result = await embedder.EmbedAsync([query], new SparseEmbeddingOptions { InputType = EmbeddingInputType.Query }, cancellationToken).ConfigureAwait(false);
        return new SearchVector([], result.Embeddings[0]);
    }

    /// <summary>The entry-wise maximum of sparse vectors.</summary>
    /// <param name="vectors">The vectors (at least one).</param>
    public static SparseVector Max(IReadOnlyList<SparseVector> vectors)
    {
        if (vectors.Count == 1)
        {
            return vectors[0];
        }

        var merged = new SortedDictionary<int, float>();
        foreach (var vector in vectors)
        {
            var indices = vector.Indices.Span;
            var values = vector.Values.Span;
            for (int i = 0; i < indices.Length; i++)
            {
                merged[indices[i]] = merged.TryGetValue(indices[i], out float value) ? MathF.Max(value, values[i]) : values[i];
            }
        }

        return new SparseVector([.. merged.Keys], [.. merged.Values]);
    }
}
