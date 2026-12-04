namespace Sharplight.Embeddings;

/// <summary>
/// Embeddings of a batch, in input order, plus token counts. The engine's result owns one pooled block that holds every vector back to
/// back (docs/api/buffers.md, #1515): <see cref="Embeddings"/> are borrowed views of it, valid until <see cref="Dispose"/>, which returns
/// the block to the model's <see cref="BufferPool"/>. Write <c>using var result = await embedder.EmbedAsync(…)</c> and copy what you keep
/// (<c>ToArray()</c>).
/// </summary>
public sealed class TextEmbeddingResult : IDisposable
{
    private readonly PooledBuffer<float>? _values;
    private readonly IReadOnlyList<ReadOnlyMemory<float>>? _rows;
    private readonly int[] _offsets;

    /// <summary>A result over a pooled block it owns: embedding i is the <paramref name="lengths"/>[i] floats after those of the embeddings before it.</summary>
    /// <param name="values">All vectors back to back; disposed by <see cref="Dispose"/>.</param>
    /// <param name="lengths">Floats per embedding (the dimensions, or tokens × dimensions for pooling "none").</param>
    /// <param name="tokenCounts">The tokens the model processed per input text.</param>
    /// <exception cref="ArgumentException">The lengths do not add up to <paramref name="values"/>' length, or the lists differ in length.</exception>
    public TextEmbeddingResult(PooledBuffer<float> values, IReadOnlyList<int> lengths, IReadOnlyList<int> tokenCounts)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(lengths);
        ArgumentNullException.ThrowIfNull(tokenCounts);
        if (lengths.Count != tokenCounts.Count)
        {
            throw new ArgumentException($"{lengths.Count} embeddings but {tokenCounts.Count} token counts.", nameof(tokenCounts));
        }

        _offsets = new int[lengths.Count + 1];
        for (int i = 0; i < lengths.Count; i++)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(lengths[i], nameof(lengths));
            _offsets[i + 1] = checked(_offsets[i] + lengths[i]);
        }

        if (_offsets[^1] != values.Length)
        {
            throw new ArgumentException($"The lengths add up to {_offsets[^1]} floats; the block holds {values.Length}.", nameof(lengths));
        }

        _values = values;
        TokenCounts = tokenCounts;
        Embeddings = new RowList(this);
    }

    /// <summary>
    /// A result over vectors the caller keeps (no pool; <see cref="Dispose"/> does nothing), for <see cref="ITextEmbedder"/> implementations
    /// whose vectors live elsewhere (fakes, remote embedders).
    /// </summary>
    /// <param name="embeddings">One embedding per input text. Not copied.</param>
    /// <param name="tokenCounts">The tokens the model processed per input text.</param>
    public TextEmbeddingResult(IReadOnlyList<ReadOnlyMemory<float>> embeddings, IReadOnlyList<int> tokenCounts)
    {
        ArgumentNullException.ThrowIfNull(embeddings);
        ArgumentNullException.ThrowIfNull(tokenCounts);
        _rows = embeddings;
        _offsets = [];
        TokenCounts = tokenCounts;
        Embeddings = embeddings;
    }

    /// <summary>
    /// One embedding per input text, in input order: borrowed views of the result's block, valid while the result is not disposed
    /// (reading a row after <see cref="Dispose"/> throws <see cref="ObjectDisposedException"/>; a view taken earlier must not be used).
    /// </summary>
    public IReadOnlyList<ReadOnlyMemory<float>> Embeddings { get; }

    /// <summary>The tokens the model processed per input text.</summary>
    public IReadOnlyList<int> TokenCounts { get; }

    /// <summary>Sum of <see cref="TokenCounts"/>.</summary>
    public int TotalTokens => TokenCounts.Sum();

    /// <summary>Whether <see cref="Dispose"/> ran (always <see langword="false"/> for results over caller memory).</summary>
    public bool IsDisposed => _values?.IsDisposed ?? false;

    /// <summary>Returns the block to its pool. Idempotent.</summary>
    public void Dispose() => _values?.Dispose();

    private ReadOnlyMemory<float> Row(int index)
    {
        if (_rows is not null)
        {
            return _rows[index];
        }

        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, _offsets.Length - 1);
        return _values!.Memory[_offsets[index].._offsets[index + 1]];
    }

    private sealed class RowList(TextEmbeddingResult owner) : IReadOnlyList<ReadOnlyMemory<float>>
    {
        public int Count => owner._offsets.Length - 1;

        public ReadOnlyMemory<float> this[int index] => owner.Row(index);

        public IEnumerator<ReadOnlyMemory<float>> GetEnumerator()
        {
            for (int i = 0; i < Count; i++)
            {
                yield return owner.Row(i);
            }
        }

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
