namespace Sharplight.Runtime.Experts;

/// <summary>
/// Which of a row's predicted experts (<see cref="ExpertPrediction"/>, its top-k best first) are read ahead: the best <see cref="MaxRanks"/>,
/// and with a positive <see cref="Mass"/> only as many of them as the row's normalized router scores need to reach that share of the row's
/// weight (at least one).
/// </summary>
/// <param name="MaxRanks">Ranks of a row read at most, or 0 or less for the default, 5/8 of k.</param>
/// <param name="Mass">Share of the row's score (0..1) the admitted ranks cover, or 0 for a fixed count.</param>
internal readonly record struct ExpertAdmission(int MaxRanks, float Mass)
{
    /// <summary>Every rank.</summary>
    public static ExpertAdmission All { get; } = new(int.MaxValue, 0);

    /// <summary>The ranks admitted of a row of <paramref name="k"/> without scores.</summary>
    public int Ranks(int k) => MaxRanks > 0 ? Math.Clamp(MaxRanks, 1, Math.Max(1, k)) : Math.Max(1, (5 * k + 7) / 8);

    /// <summary>The ranks admitted of a row whose normalized scores (best first, summing to 1) are <paramref name="weights"/>.</summary>
    public int Ranks(ReadOnlySpan<float> weights)
    {
        int n = Ranks(weights.Length);
        if (Mass <= 0)
        {
            return n;
        }

        float covered = 0;
        for (int j = 0; j < n; j++)
        {
            covered += weights[j];
            if (covered >= Mass)
            {
                return j + 1;
            }
        }

        return n;
    }
}
