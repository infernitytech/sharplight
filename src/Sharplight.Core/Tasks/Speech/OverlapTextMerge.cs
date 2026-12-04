using System.Text;

namespace Sharplight.Speech;

/// <summary>
/// Joins the texts of two overlapping chunks of a recording (<see cref="WaveformChunking"/> with an overlap) of a recognizer without timestamp
/// tokens, so that the words both chunks heard are kept once (#1461): the earlier chunk's last words and the later chunk's first words, as many as
/// the shared audio and a margin can hold (estimated from each chunk's words per second), are aligned (Smith-Waterman over words compared in
/// lower case without punctuation, matched only where the shared audio puts them), and the text switches from the earlier chunk to the later one at the middle aligned pair: words before it
/// come from the earlier chunk, words after it from the later one, the pair's word from the chunk that heard it farther from its edge. Each chunk heard the words around the cut with audio on both sides, so the
/// partial words at either chunk's edge are left out. Without an aligned word (the shared audio is silent, or the chunks disagree) the texts
/// are joined whole. Languages written without spaces (<see cref="WaveformChunking.Separator"/>) are aligned character by character.
/// </summary>
internal static class OverlapTextMerge
{
    /// <summary>The audio beyond the shared stretch whose words are also aligned, in seconds (speech rate varies within a chunk).</summary>
    internal const double MarginSeconds = 2;

    /// <summary>How far (in seconds) the places of two matching words, estimated from each chunk's mean rate, may disagree for a full match.</summary>
    internal const double PlaceToleranceSeconds = 1;

    private const int MatchScore = 2;
    private const int MismatchScore = -1;
    private const int GapScore = -1;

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
        // not at all further away (a phrase repeated or misheard nearby is not matched at the wrong place). Of equally good alignments the one
        // whose last pair lies nearest its place wins.
        double rateA = a.Count / Math.Max(aSeconds, 1e-3);
        double rateB = b.Count / Math.Max(bSeconds, 1e-3);
        var deviation = new double[tailCount, headCount];
        var similarity = new int[tailCount, headCount];
        for (int i = 0; i < tailCount; i++)
        {
            for (int j = 0; j < headCount; j++)
            {
                deviation[i, j] = Math.Abs(((tailCount - i - 0.5) / rateA) + ((j + 0.5) / rateB) - sharedSeconds);
                int text = Similarity(aKeys[i], bKeys[j]);
                similarity[i, j] = text <= 0 ? text
                    : deviation[i, j] <= PlaceToleranceSeconds ? MatchScore
                    : deviation[i, j] <= 2 * PlaceToleranceSeconds ? MatchScore / 2
                    : MismatchScore;
            }
        }

        var score = new int[tailCount + 1, headCount + 1];
        int best = 0;
        int bestI = 0;
        int bestJ = 0;
        double bestDeviation = double.PositiveInfinity;
        for (int i = 1; i <= tailCount; i++)
        {
            for (int j = 1; j <= headCount; j++)
            {
                int diagonal = score[i - 1, j - 1] + similarity[i - 1, j - 1];
                int value = Math.Max(0, Math.Max(diagonal, Math.Max(score[i - 1, j] + GapScore, score[i, j - 1] + GapScore)));
                score[i, j] = value;
                if (value > 0 && value >= best && (value > best || deviation[i - 1, j - 1] < bestDeviation))
                {
                    (best, bestI, bestJ, bestDeviation) = (value, i, j, deviation[i - 1, j - 1]);
                }
            }
        }

        var pairs = new List<(int A, int B)>();
        int x = bestI;
        int y = bestJ;
        while (x > 0 && y > 0 && score[x, y] > 0)
        {
            int pair = similarity[x - 1, y - 1];
            if (score[x, y] == score[x - 1, y - 1] + pair)
            {
                if (pair > 0)
                {
                    pairs.Add((x - 1, y - 1));
                }

                x--;
                y--;
            }
            else if (score[x, y] == score[x - 1, y] + GapScore)
            {
                x--;
            }
            else
            {
                y--;
            }
        }

        if (pairs.Count == 0)
        {
            return (a.Count, 0, 0);
        }

        pairs.Reverse();
        var (pa, pb) = pairs[(pairs.Count - 1) / 2];
        // The switch word itself from the chunk that heard it farther from its edge (a chunk's last or first word is often punctuated or
        // capitalized as if the text ended or started there).
        bool fromA = tailCount - 1 - pa >= pb;
        return fromA ? (tail + pa + 1, pb + 1, pairs.Count) : (tail + pa, pb, pairs.Count);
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

        return a == b ? MatchScore : MismatchScore;
    }
}
