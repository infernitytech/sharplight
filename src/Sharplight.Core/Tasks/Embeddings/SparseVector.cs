namespace Sharplight.Embeddings;

/// <summary>A sparse vector: the non-zero entries, as ascending <see cref="Indices"/> (vocabulary ids) with their <see cref="Values"/>.</summary>
public sealed class SparseVector
{
    /// <summary>Creates a vector from ascending, distinct indices and their values (both are copied).</summary>
    /// <param name="indices">Ascending, distinct indices.</param>
    /// <param name="values">The value of each index.</param>
    /// <exception cref="ArgumentException">The lengths differ or the indices are not ascending.</exception>
    public SparseVector(ReadOnlySpan<int> indices, ReadOnlySpan<float> values)
        : this(indices.ToArray(), values.ToArray(), validate: true)
    {
    }

    /// <summary>Takes ownership of <paramref name="indices"/> and <paramref name="values"/>.</summary>
    private SparseVector(int[] indices, float[] values, bool validate)
    {
        if (validate)
        {
            if (indices.Length != values.Length)
            {
                throw new ArgumentException($"{indices.Length} indices but {values.Length} values.", nameof(values));
            }

            for (int i = 1; i < indices.Length; i++)
            {
                if (indices[i] <= indices[i - 1])
                {
                    throw new ArgumentException("Indices must be ascending and distinct.", nameof(indices));
                }
            }
        }

        Indices = indices;
        Values = values;
        _indices = indices;
        _values = values;
    }

    private readonly int[] _indices;
    private readonly float[] _values;

    /// <summary>The indices of the non-zero entries, ascending.</summary>
    public ReadOnlyMemory<int> Indices { get; }

    /// <summary>The value of each entry of <see cref="Indices"/>.</summary>
    public ReadOnlyMemory<float> Values { get; }

    /// <summary>Number of non-zero entries.</summary>
    public int Count => Indices.Length;

    /// <summary>The non-zero entries of a dense vector, optionally only the <paramref name="maxEntries"/> largest.</summary>
    /// <param name="dense">The dense vector.</param>
    /// <param name="maxEntries">Most entries kept (the largest values), or null for all.</param>
    /// <returns>The sparse vector.</returns>
    public static SparseVector FromDense(ReadOnlySpan<float> dense, int? maxEntries = null)
    {
        var idx = new List<int>();
        for (int i = 0; i < dense.Length; i++)
        {
            if (dense[i] != 0)
            {
                idx.Add(i);
            }
        }

        if (maxEntries is int k && k >= 0 && idx.Count > k)
        {
            var d = dense.ToArray();
            idx = [.. idx.OrderByDescending(i => d[i]).ThenBy(i => i).Take(k).Order()];
        }

        var values = new float[idx.Count];
        for (int i = 0; i < idx.Count; i++)
        {
            values[i] = dense[idx[i]];
        }

        return new SparseVector([.. idx], values, validate: false);
    }

    /// <summary>The value at <paramref name="index"/> (0 when the entry is not stored).</summary>
    /// <param name="index">The index.</param>
    /// <returns>The value.</returns>
    public float this[int index] => Array.BinarySearch(_indices, index) is >= 0 and var i ? _values[i] : 0;

    /// <summary>Dot product with <paramref name="other"/> (a merge over the sorted indices).</summary>
    /// <param name="other">The other vector.</param>
    /// <returns>The dot product.</returns>
    public float Dot(SparseVector other)
    {
        ArgumentNullException.ThrowIfNull(other);
        float sum = 0;
        int i = 0, j = 0;
        while (i < _indices.Length && j < other._indices.Length)
        {
            int a = _indices[i], b = other._indices[j];
            if (a == b)
            {
                sum += _values[i++] * other._values[j++];
            }
            else if (a < b)
            {
                i++;
            }
            else
            {
                j++;
            }
        }

        return sum;
    }

    /// <summary>The <paramref name="count"/> largest entries, largest first.</summary>
    /// <param name="count">How many.</param>
    /// <returns>(index, weight) pairs.</returns>
    public IEnumerable<(int Index, float Weight)> Top(int count)
        => _indices.Select((index, i) => (index, _values[i])).OrderByDescending(e => e.Item2).ThenBy(e => e.index).Take(count);
}
