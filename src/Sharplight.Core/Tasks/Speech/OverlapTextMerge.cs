using System.Text;

namespace Sharplight.Speech;

/// <summary>
/// Joins the texts of two overlapping chunks of a recording (<see cref="WaveformChunking"/> with an overlap) of a recognizer without timestamp
/// tokens, so that the words both chunks heard are kept once (#1461): the earlier chunk's last words and the later chunk's first words, as many as
/// the shared audio and a margin can hold (estimated from each chunk's words per second), are aligned (Smith-Waterman over words compared in
/// lower case without punctuation, matched only where the shared audio puts them; words spelled a little differently, "Catalogue." / "catalog",
/// match at a lower score, #2266), and the text switches from the earlier chunk to the later one at the middle aligned pair: words before it
/// come from the earlier chunk, words after it from the later one, the pair's word from the chunk that heard it farther from its edge. Each chunk heard the words around the cut with audio on both sides, so the
/// partial words at either chunk's edge are left out. An alignment only counts when the texts support it (#2251): the words the switch drops
/// beyond the aligned ones must be few against them, or resemble the other chunk's words at the same place. Chunks cut in a pause share no
/// word, and a common word of the two sentences ("guardians of our democracy." / "All of us owe them") is no switch point. Without a supported
/// alignment (the shared audio is silent, the chunks disagree, or the match is ambiguous) the texts are joined whole: a doubled word shows,
/// a dropped one does not. Languages written without spaces (<see cref="WaveformChunking.Separator"/>) are aligned character by character.
/// </summary>
internal static class OverlapTextMerge
{
    /// <summary>The audio beyond the shared stretch whose words are also aligned, in seconds (speech rate varies within a chunk).</summary>
    internal const double MarginSeconds = 2;

    /// <summary>How far (in seconds) the places of two matching words, estimated from each chunk's mean rate, may disagree for a full match.</summary>
    internal const double PlaceToleranceSeconds = 1;

    private const int MatchScore = 2;

    /// <summary>The score of two words that differ but resemble each other (<see cref="Resembles"/>, both at least <see cref="ResembleLetters"/> long).</summary>
    private const int ResembleScore = 1;

    /// <summary>The fewest letters of each word of a resembling pair (shorter ones, "the" / "they", are too often different words).</summary>
    internal const int ResembleLetters = 4;
    private const int MismatchScore = -1;
    private const int GapScore = -1;

    /// <summary>The least support (see <c>Support</c>) of an alignment the text switches chunks at.</summary>
    internal const int MinSupport = 2;

    /// <summary>The words (or, for <paramref name="unspaced"/> text, the characters) of <paramref name="text"/>.</summary>
    /// <param name="text">A chunk's text.</param>
    /// <param name="unspaced">True for a language written without spaces.</param>
    public static List<string> Words(string text, bool unspaced)
        => unspaced
            ? [.. text.Trim().EnumerateRunes().Select(r => r.ToString())]
            : [.. text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)];

    /// <summary>The text of <paramref name="words"/> (from <see cref="Words"/>).</summary>
    /// <param name="words">The words.</param>
    /// <param name="unspaced">True for a language written without spaces.</param>
    public static string Join(IEnumerable<string> words, bool unspaced) => string.Join(unspaced ? "" : " ", words);

    /// <summary>
    /// Where the text switches from the earlier chunk's words <paramref name="a"/> to the later chunk's words <paramref name="b"/>: the earlier
    /// chunk's words to keep (a prefix of <paramref name="a"/>) and the later chunk's words to skip; and the number of aligned words (0: the two
    /// are joined whole).
    /// </summary>
    /// <param name="a">The earlier chunk's words (those not yet emitted).</param>
    /// <param name="aSeconds">The audio <paramref name="a"/> was heard in.</param>
    /// <param name="b">The later chunk's words.</param>
    /// <param name="bSeconds">The audio of the later chunk.</param>
    /// <param name="sharedSeconds">The audio both chunks heard (the end of the earlier, the start of the later).</param>
    public static (int KeepA, int SkipB, int Matches) Align(IReadOnlyList<string> a, double aSeconds, IReadOnlyList<string> b, double bSeconds,
        double sharedSeconds)
    {
        if (a.Count == 0 || b.Count == 0)
        {
            return (a.Count, 0, 0);
        }

        int tailCount = RegionWords(a.Count, aSeconds, sharedSeconds);
        int headCount = RegionWords(b.Count, bSeconds, sharedSeconds);
        int tail = a.Count - tailCount;
        string[] aKeys = [.. a.Skip(tail).Select(Key)];
        string[] bKeys = [.. b.Take(headCount).Select(Key)];

        // Smith-Waterman local alignment over words that agree in text and place: a pair counts fully when the time from A's word to A's end plus
        // the time from B's start to B's word (by each chunk's mean rate) is within a second of the shared audio, half within two seconds, and
        // not at all further away (a phrase repeated or misheard nearby is not matched at the wrong place).
        double rateA = a.Count / Math.Max(aSeconds, 1e-3);
        double rateB = b.Count / Math.Max(bSeconds, 1e-3);
        var deviation = new double[tailCount, headCount];
        var similarity = new int[tailCount, headCount];
        for (int i = 0; i < tailCount; i++)
        {
            for (int j = 0; j < headCount; j++)
            {
                deviation[i, j] = Math.Abs(((tailCount - i - 0.5) / rateA) + ((j + 0.5) / rateB) - sharedSeconds);
                // Resembling words (spelled or heard a little differently, #2266) only count at their place.
                int text = Similarity(aKeys[i], bKeys[j]);
                similarity[i, j] = text <= 0 ? text
                    : deviation[i, j] <= PlaceToleranceSeconds ? text
                    : deviation[i, j] <= 2 * PlaceToleranceSeconds && text == MatchScore ? MatchScore / 2
                    : MismatchScore;
            }
        }

        var score = new int[tailCount + 1, headCount + 1];
        for (int i = 1; i <= tailCount; i++)
        {
            for (int j = 1; j <= headCount; j++)
            {
                int diagonal = score[i - 1, j - 1] + similarity[i - 1, j - 1];
                score[i, j] = Math.Max(0, Math.Max(diagonal, Math.Max(score[i - 1, j] + GapScore, score[i, j - 1] + GapScore)));
            }
        }

        // Every alignment that ends in a matched pair is a candidate; the one with the most support wins (then the higher score, then the
        // last pair nearest its place), and none without enough support (#2251).
        List<(int A, int B)>? pairs = null;
        int bestSupport = MinSupport - 1;
        int bestScore = 0;
        double bestDeviation = double.PositiveInfinity;
        var candidate = new List<(int A, int B)>();
        for (int i = 1; i <= tailCount; i++)
        {
            for (int j = 1; j <= headCount; j++)
            {
                if (similarity[i - 1, j - 1] <= 0 || score[i, j] != score[i - 1, j - 1] + similarity[i - 1, j - 1])
                {
                    continue;
                }

                Trace(score, similarity, i, j, candidate);
                int support = Support(a, b, tail, candidate);
                if (support > bestSupport || (support == bestSupport && pairs is not null
                    && (score[i, j] > bestScore || (score[i, j] == bestScore && deviation[i - 1, j - 1] < bestDeviation))))
                {
                    (bestSupport, bestScore, bestDeviation) = (support, score[i, j], deviation[i - 1, j - 1]);
                    pairs = [.. candidate];
                }
            }
        }

        if (pairs is null)
        {
            return (a.Count, 0, 0);
        }

        // The middle pair of equal words (a resembling pair is one chunk's word misheard or misspelled: switching there would keep it), or
        // of all pairs when none are equal.
        var equal = pairs.Where(p => aKeys[p.A] == bKeys[p.B]).ToList();
        var switchPairs = equal.Count > 0 ? equal : pairs;
        var (pa, pb) = switchPairs[(switchPairs.Count - 1) / 2];
        // The switch word itself from the chunk that heard it farther from its edge (a chunk's last or first word is often punctuated or
        // capitalized as if the text ended or started there).
        bool fromA = tailCount - 1 - pa >= pb;
        return fromA ? (tail + pa + 1, pb + 1, pairs.Count) : (tail + pa, pb, pairs.Count);
    }

    // The matched pairs (in text order) of the best local alignment that ends at cell (i, j).
    private static void Trace(int[,] score, int[,] similarity, int i, int j, List<(int A, int B)> pairs)
    {
        pairs.Clear();
        while (i > 0 && j > 0 && score[i, j] > 0)
        {
            int pair = similarity[i - 1, j - 1];
            if (score[i, j] == score[i - 1, j - 1] + pair)
            {
                if (pair > 0)
                {
                    pairs.Add((i - 1, j - 1));
                }

                i--;
                j--;
            }
            else if (score[i, j] == score[i - 1, j] + GapScore)
            {
                i--;
            }
            else
            {
                j--;
            }
        }

        pairs.Reverse();
    }

    /// <summary>
    /// How well the texts support that the aligned <paramref name="pairs"/> are the same spoken words (at least <see cref="MinSupport"/> to
    /// switch chunks there). Switching drops the earlier chunk's words after the pairs and the later chunk's words before them. If the pairs
    /// are the same audio, the other chunk heard those words too, right beside its own aligned words, so each dropped word is compared with
    /// its counterpart there: one that resembles it (<see cref="Resembles"/>: cut off by the chunk's edge, or heard a little differently)
    /// confirms the alignment, any other speaks against it. Two for each pair of equal words and one for a resembling pair (#2266), one for each confirmed word, minus two for each unconfirmed
    /// word, and two when one chunk's edge has no unconfirmed word (the pairs reach the earlier chunk's end or the later chunk's start, where
    /// the shared audio is). So a dropped word no chunk confirms needs an aligned word more, and a common word of two different places
    /// ("guardians of our democracy." / "All of us owe them") has no support.
    /// </summary>
    private static int Support(IReadOnlyList<string> a, IReadOnlyList<string> b, int tail, List<(int A, int B)> pairs)
    {
        int confirmed = 0;
        int after = 0;
        int lastA = tail + pairs[^1].A;
        int lastB = pairs[^1].B;
        for (int k = 1; lastA + k < a.Count; k++)
        {
            string word = Key(a[lastA + k]);
            if (word.Length == 0)
            {
                continue;
            }

            if (lastB + k < b.Count && Resembles(word, Key(b[lastB + k])))
            {
                confirmed++;
            }
            else
            {
                after++;
            }
        }

        int before = 0;
        int firstA = tail + pairs[0].A;
        int firstB = pairs[0].B;
        for (int k = 1; firstB - k >= 0; k++)
        {
            string word = Key(b[firstB - k]);
            if (word.Length == 0)
            {
                continue;
            }

            if (firstA - k >= 0 && Resembles(word, Key(a[firstA - k])))
            {
                confirmed++;
            }
            else
            {
                before++;
            }
        }

        int paired = pairs.Sum(p => Key(a[tail + p.A]) == Key(b[p.B]) ? 2 : 1);
        return paired + confirmed - (2 * (after + before)) + (after == 0 || before == 0 ? 2 : 0);
    }

    /// <summary>
    /// True when two word keys may be the same spoken word: equal, alike over at least half the longer one at the start or at the end (two
    /// letters or more; a word cut off at a chunk's edge), or at most a third of its letters apart (edit distance).
    /// </summary>
    internal static bool Resembles(string x, string y)
    {
        if (x.Length == 0 || y.Length == 0)
        {
            return false;
        }

        if (x == y)
        {
            return true;
        }

        var (shorter, longer) = x.Length <= y.Length ? (x, y) : (y, x);
        int start = 0;
        while (start < shorter.Length && shorter[start] == longer[start])
        {
            start++;
        }

        int end = 0;
        while (end < shorter.Length && shorter[^(end + 1)] == longer[^(end + 1)])
        {
            end++;
        }

        int alike = Math.Max(start, end);
        if (alike >= 2 && 2 * alike >= longer.Length)
        {
            return true;
        }

        var row = new int[shorter.Length + 1];
        for (int j = 0; j <= shorter.Length; j++)
        {
            row[j] = j;
        }

        for (int i = 1; i <= longer.Length; i++)
        {
            int diagonal = row[0];
            row[0] = i;
            for (int j = 1; j <= shorter.Length; j++)
            {
                int above = row[j];
                row[j] = Math.Min(Math.Min(row[j] + 1, row[j - 1] + 1), diagonal + (longer[i - 1] == shorter[j - 1] ? 0 : 1));
                diagonal = above;
            }
        }

        return 3 * row[shorter.Length] <= longer.Length;
    }

    /// <summary>
    /// <paramref name="text"/> continuing <paramref name="before"/> without an aligned word: its first letter in lower case when the text before
    /// does not end a sentence and the first word also occurs in lower case in either text (a capitalized sentence start of the later chunk, not
    /// a name or a noun that is always capitalized).
    /// </summary>
    /// <param name="before">The text before.</param>
    /// <param name="text">The continuation.</param>
    public static string Continue(string before, string text)
    {
        string end = before.TrimEnd();
        if (end.Length == 0 || text.Length < 2 || ".!?…。！？".Contains(end[^1]) || !char.IsUpper(text[0]))
        {
            return text;
        }

        int space = text.IndexOf(' ', StringComparison.Ordinal);
        string first = space < 0 ? text : text[..space];
        if (first.Skip(1).Any(char.IsUpper))
        {
            return text;
        }

        string lower = char.ToLowerInvariant(first[0]) + first[1..];
        string key = Key(lower);
        bool seenLower = Words(before, false).Concat(Words(text, false).Skip(1)).Any(w => w.Length > 0 && char.IsLower(w[0]) && Key(w) == key);
        return seenLower ? lower + text[first.Length..] : text;
    }

    /// <summary>A word as chunks compare it: lower case, letters and digits only (chunks may punctuate or capitalize a word differently).</summary>
    internal static string Key(string word)
    {
        var key = new StringBuilder(word.Length);
        foreach (char c in word)
        {
            if (char.IsLetterOrDigit(c))
            {
                key.Append(char.ToLowerInvariant(c));
            }
        }

        return key.ToString();
    }

    // The words of a chunk's edge that may have been heard in the shared audio: by the chunk's mean rate, with a margin, and at least two.
    private static int RegionWords(int count, double seconds, double sharedSeconds)
    {
        double rate = count / Math.Max(seconds, 1e-3);
        return Math.Min(count, (int)Math.Ceiling(rate * (sharedSeconds + MarginSeconds)) + 2);
    }

    // Words without letters or digits (punctuation of an unspaced text) neither score nor cost.
    private static int Similarity(string a, string b)
    {
        if (a.Length == 0 || b.Length == 0)
        {
            return a.Length == 0 && b.Length == 0 ? 0 : MismatchScore;
        }

        return a == b ? MatchScore
            : a.Length >= ResembleLetters && b.Length >= ResembleLetters && Resembles(a, b) ? ResembleScore
            : MismatchScore;
    }
}
