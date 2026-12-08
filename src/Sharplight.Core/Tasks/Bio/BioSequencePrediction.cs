namespace Sharplight.Bio;

/// <summary>
/// The masked-LM output for one sequence: per residue position (special tokens left out) the natural-log probabilities of every entry of
/// <see cref="Vocabulary"/>. <see cref="LogProbabilities"/> and <see cref="Position(int)"/> are borrowed views of a pooled buffer the prediction owns,
/// valid until <see cref="Dispose"/>.
/// </summary>
public sealed class BioSequencePrediction : IDisposable
{
    private readonly PooledBuffer<float> _owner;
    private readonly int _overlappingKmer;

    /// <summary>Creates a prediction over <paramref name="logProbabilities"/> (row-major, one row of <paramref name="vocabulary"/>.Count floats per token).</summary>
    /// <param name="logProbabilities">The rows; disposed by <see cref="Dispose"/>.</param>
    /// <param name="vocabulary">The vocabulary entries in row order.</param>
    /// <param name="tokenIds">The input's residue tokens (special tokens left out).</param>
    /// <param name="overlappingKmer">The k of tokens that are overlapping k-mers (DNABERT; each position then adds one residue), 0 otherwise.</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public BioSequencePrediction(PooledBuffer<float> logProbabilities, IReadOnlyList<string> vocabulary, IReadOnlyList<int> tokenIds, int overlappingKmer = 0)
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
        _overlappingKmer = overlappingKmer;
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
    /// The most likely entry at every position among the residue entries (made of letters only: ESM's amino acids, the Nucleotide Transformer's
    /// 6-mers and single nucleotides, DNABERT-2's BPE pieces), joined: the model's reconstruction of the sequence, with masked positions filled in.
    /// With overlapping k-mers (DNABERT) every position contributes its k-mer's first letter and the last position its whole k-mer.
    /// </summary>
    public string MostLikelySequence()
    {
        var text = new System.Text.StringBuilder(Length);
        for (int p = 0; p < Length; p++)
        {
            var row = Position(p);
            int best = -1;
            for (int v = 0; v < row.Length; v++)
            {
                if (IsResidueEntry(Vocabulary[v]) && (best < 0 || row[v] > row[best]))
                {
                    best = v;
                }
            }

            string piece = best < 0 ? "?" : Vocabulary[best];
            text.Append(_overlappingKmer > 1 && p < Length - 1 ? piece[..1] : piece);
        }

        return text.ToString();
    }

    private static bool IsResidueEntry(string entry)
    {
        foreach (char c in entry)
        {
            if (!char.IsLetter(c))
            {
                return false;
            }
        }

        return entry.Length > 0;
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
