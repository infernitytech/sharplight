namespace Sharplight.Bio;

/// <summary>
/// The masked-LM output for one sequence: per residue position (special tokens left out) the natural-log probabilities of every entry of
/// <see cref="Vocabulary"/>. <see cref="LogProbabilities"/> and <see cref="Position(int)"/> are borrowed views of a pooled buffer the prediction owns,
/// valid until <see cref="Dispose"/>.
/// </summary>
public sealed class BioSequencePrediction : IDisposable
{
    private readonly PooledBuffer<float> _owner;

    /// <summary>Creates a prediction over <paramref name="logProbabilities"/> (row-major, one row of <paramref name="vocabulary"/>.Count floats per token).</summary>
    /// <param name="logProbabilities">The rows; disposed by <see cref="Dispose"/>.</param>
    /// <param name="vocabulary">The vocabulary entries in row order.</param>
    /// <param name="tokenIds">The input's residue tokens (special tokens left out).</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public BioSequencePrediction(PooledBuffer<float> logProbabilities, IReadOnlyList<string> vocabulary, IReadOnlyList<int> tokenIds)
    {
        ArgumentNullException.ThrowIfNull(logProbabilities);
        ArgumentNullException.ThrowIfNull(vocabulary);
        ArgumentNullException.ThrowIfNull(tokenIds);
        if (vocabulary.Count == 0 || logProbabilities.Length != vocabulary.Count * tokenIds.Count)
        {
            throw new ArgumentException($"{logProbabilities.Length} values are not {tokenIds.Count} rows of {vocabulary.Count}.", nameof(logProbabilities));
        }

        _owner = logProbabilities;
        Vocabulary = vocabulary;
        TokenIds = tokenIds;
    }

    /// <summary>The vocabulary entries, in the order of each row.</summary>
    public IReadOnlyList<string> Vocabulary { get; }

    /// <summary>The input's residue tokens (special tokens left out), one per row.</summary>
    public IReadOnlyList<int> TokenIds { get; }

    /// <summary>Number of positions (rows).</summary>
    public int Length => TokenIds.Count;

    /// <summary>All rows, row-major: a borrowed view, valid until <see cref="Dispose"/> (throws <see cref="ObjectDisposedException"/> afterwards).</summary>
    public ReadOnlyMemory<float> LogProbabilities
    {
        get
        {
            ObjectDisposedException.ThrowIf(_owner.IsDisposed, this);
            return _owner.Memory;
        }
    }

    /// <summary>The log-probabilities at <paramref name="position"/> (0-based residue index): a view of <see cref="LogProbabilities"/>, valid until <see cref="Dispose"/>.</summary>
    /// <param name="position">The 0-based position.</param>
    public ReadOnlySpan<float> Position(int position)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(position);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(position, Length);
        return LogProbabilities.Span.Slice(position * Vocabulary.Count, Vocabulary.Count);
    }

    /// <summary>The log-probability of <paramref name="token"/> (a vocabulary entry such as <c>A</c>) at <paramref name="position"/>.</summary>
    /// <param name="position">The 0-based position.</param>
    /// <param name="token">The vocabulary entry.</param>
    /// <exception cref="ArgumentException"><paramref name="token"/> is not in the vocabulary.</exception>
    public float LogProbability(int position, string token)
    {
        int index = IndexOf(token);
        return index >= 0 ? Position(position)[index] : throw new ArgumentException($"'{token}' is not in the vocabulary.", nameof(token));
    }

    /// <summary>
    /// The most likely entry at every position among the entries that are one character long (the residue letters), joined: the model's
    /// reconstruction of the sequence, with masked positions filled in.
    /// </summary>
    public string MostLikelySequence()
    {
        var chars = new char[Length];
        for (int p = 0; p < Length; p++)
        {
            var row = Position(p);
            int best = -1;
            for (int v = 0; v < row.Length; v++)
            {
                if (Vocabulary[v].Length == 1 && char.IsLetter(Vocabulary[v][0]) && (best < 0 || row[v] > row[best]))
                {
                    best = v;
                }
            }

            chars[p] = best < 0 ? '?' : Vocabulary[best][0];
        }

        return new string(chars);
    }

    private int IndexOf(string token)
    {
        for (int v = 0; v < Vocabulary.Count; v++)
        {
            if (string.Equals(Vocabulary[v], token, StringComparison.Ordinal))
            {
                return v;
            }
        }

        return -1;
    }

    /// <summary>Whether <see cref="Dispose"/> ran.</summary>
    public bool IsDisposed => _owner.IsDisposed;

    /// <summary>Returns the buffer to its pool. Idempotent.</summary>
    public void Dispose() => _owner.Dispose();
}
