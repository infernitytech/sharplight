namespace Sharplight.Bio;

/// <summary>
/// Predicted residue-residue contacts of one sequence (<see cref="IBioSequenceModel.PredictContactsAsync"/>): an L × L map, L the residues
/// (special tokens left out), whose entry (i, j) is the probability that residues i and j are in contact (ESM: Cβ atoms within 8 Å). The map
/// is symmetric. <see cref="Probabilities"/> and <see cref="Row(int)"/> are borrowed views of a pooled buffer the map owns, valid until
/// <see cref="Dispose"/>.
/// </summary>
public sealed class BioContactMap : IDisposable
{
    private readonly PooledBuffer<float> _owner;

    /// <summary>Creates a map over <paramref name="probabilities"/> (row-major, <paramref name="tokenIds"/>.Count² floats).</summary>
    /// <param name="probabilities">The map; disposed by <see cref="Dispose"/>.</param>
    /// <param name="tokenIds">The input's residue tokens (special tokens left out), one per row and column.</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public BioContactMap(PooledBuffer<float> probabilities, IReadOnlyList<int> tokenIds)
    {
        ArgumentNullException.ThrowIfNull(probabilities);
        ArgumentNullException.ThrowIfNull(tokenIds);
        if (probabilities.Length != (long)tokenIds.Count * tokenIds.Count)
        {
            throw new ArgumentException($"{probabilities.Length} values are not a {tokenIds.Count} × {tokenIds.Count} map.", nameof(probabilities));
        }

        _owner = probabilities;
        TokenIds = tokenIds;
    }

    /// <summary>The input's residue tokens (special tokens left out), one per row and column.</summary>
    public IReadOnlyList<int> TokenIds { get; }

    /// <summary>Number of residues (rows and columns).</summary>
    public int Length => TokenIds.Count;

    /// <summary>The whole map, row-major: a borrowed view, valid until <see cref="Dispose"/> (throws <see cref="ObjectDisposedException"/> afterwards).</summary>
    public ReadOnlyMemory<float> Probabilities
    {
        get
        {
            ObjectDisposedException.ThrowIf(_owner.IsDisposed, this);
            return _owner.Memory;
        }
    }

    /// <summary>The contact probability of residues <paramref name="i"/> and <paramref name="j"/> (0-based).</summary>
    /// <param name="i">The first residue.</param>
    /// <param name="j">The second residue.</param>
    public float this[int i, int j]
    {
        get
        {
            ArgumentOutOfRangeException.ThrowIfNegative(j);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(j, Length);
            return Row(i)[j];
        }
    }

    /// <summary>The contact probabilities of residue <paramref name="i"/> with every residue: a view of <see cref="Probabilities"/>, valid until <see cref="Dispose"/>.</summary>
    /// <param name="i">The 0-based residue.</param>
    public ReadOnlySpan<float> Row(int i)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(i);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(i, Length);
        return Probabilities.Span.Slice(i * Length, Length);
    }

    /// <summary>Whether <see cref="Dispose"/> ran.</summary>
    public bool IsDisposed => _owner.IsDisposed;

    /// <summary>Returns the buffer to its pool. Idempotent.</summary>
    public void Dispose() => _owner.Dispose();
}
