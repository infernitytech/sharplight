namespace Sharplight.Bio;

/// <summary>
/// The embedding of one sequence: <see cref="Vector"/> is the mean of the final hidden states over the residue tokens (special tokens left out),
/// <see cref="Residues"/> one hidden state per residue token when asked for (<see cref="BioSequenceEmbeddingOptions.IncludeResidues"/>). Both are
/// borrowed views of a pooled buffer the embedding owns, valid until <see cref="Dispose"/> (or the disposal of the <see cref="BioSequenceEmbeddingResult"/>
/// holding it).
/// </summary>
public sealed class BioSequenceEmbedding : IDisposable
{
    private readonly PooledBuffer<float> _owner;

    /// <summary>Creates an embedding over <paramref name="values"/>: the <paramref name="dimensions"/> floats of the mean, then optionally one row per residue token.</summary>
    /// <param name="values">The floats; disposed by <see cref="Dispose"/>.</param>
    /// <param name="dimensions">Floats per vector.</param>
    /// <param name="tokenIds">The residue tokens (special tokens left out).</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public BioSequenceEmbedding(PooledBuffer<float> values, int dimensions, IReadOnlyList<int> tokenIds)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(tokenIds);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        if (values.Length != dimensions && values.Length != dimensions * (1 + tokenIds.Count))
        {
            throw new ArgumentException($"{values.Length} values do not hold a {dimensions}-float mean (and {tokenIds.Count} residue rows).", nameof(values));
        }

        _owner = values;
        Dimensions = dimensions;
        TokenIds = tokenIds;
    }

    /// <summary>Floats per vector.</summary>
    public int Dimensions { get; }

    /// <summary>The residue tokens of the sequence (special tokens left out), one per row of <see cref="Residues"/>.</summary>
    public IReadOnlyList<int> TokenIds { get; }

    /// <summary>The mean over the residue tokens: a borrowed view, valid until <see cref="Dispose"/> (throws <see cref="ObjectDisposedException"/> afterwards).</summary>
    public ReadOnlyMemory<float> Vector => Values[..Dimensions];

    /// <summary>
    /// One vector per residue token, row-major (<see cref="TokenIds"/>.Count × <see cref="Dimensions"/>), or empty when not asked for: a borrowed view,
    /// valid until <see cref="Dispose"/>.
    /// </summary>
    public ReadOnlyMemory<float> Residues => Values[Dimensions..];

    /// <summary>Whether <see cref="Dispose"/> ran.</summary>
    public bool IsDisposed => _owner.IsDisposed;

    private ReadOnlyMemory<float> Values
    {
        get
        {
            ObjectDisposedException.ThrowIf(_owner.IsDisposed, this);
            return _owner.Memory;
        }
    }

    /// <summary>Returns the buffer to its pool. Idempotent.</summary>
    public void Dispose() => _owner.Dispose();
}
