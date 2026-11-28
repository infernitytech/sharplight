namespace Sharplight.Llm.Embeddings;

/// <summary>
/// The token vectors of one text: <see cref="Count"/> rows of <see cref="Dimensions"/> floats, row-major in <see cref="Values"/>, with the token id
/// each row belongs to.
/// </summary>
public sealed class MultiVectorEmbedding
{
    /// <summary>Creates an embedding over <paramref name="values"/> (row-major, <paramref name="dimensions"/> floats per row).</summary>
    /// <param name="values">The vectors.</param>
    /// <param name="dimensions">Floats per vector.</param>
    /// <param name="tokenIds">The token id of each vector, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public MultiVectorEmbedding(float[] values, int dimensions, IReadOnlyList<int>? tokenIds = null)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        if (values.Length % dimensions != 0)
        {
            throw new ArgumentException($"{values.Length} values are not a whole number of {dimensions}-float vectors.", nameof(values));
        }

        if (tokenIds is not null && tokenIds.Count != values.Length / dimensions)
        {
            throw new ArgumentException($"{tokenIds.Count} token ids for {values.Length / dimensions} vectors.", nameof(tokenIds));
        }

        Values = values;
        Dimensions = dimensions;
        TokenIds = tokenIds ?? [];
    }

    /// <summary>All vectors, row-major.</summary>
    public float[] Values { get; }

    /// <summary>Floats per vector.</summary>
    public int Dimensions { get; }

    /// <summary>Number of vectors.</summary>
    public int Count => Values.Length / Dimensions;

    /// <summary>The token id of each vector (empty when unknown).</summary>
    public IReadOnlyList<int> TokenIds { get; }

    /// <summary>Vector <paramref name="index"/>.</summary>
    /// <param name="index">The row.</param>
    /// <returns>The vector's floats.</returns>
    public ReadOnlySpan<float> Vector(int index) => Values.AsSpan(index * Dimensions, Dimensions);
}
