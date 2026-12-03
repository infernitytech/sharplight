using System.Text;

namespace Sharplight.Tokenizers;

/// <summary>
/// Splits text around special (control / user-defined) token strings, longest first. Tokens listed in <see cref="TokenizerData.LstripIds"/> /
/// <see cref="TokenizerData.RstripIds"/> take the whitespace next to them into the match (Hugging Face's added-token lstrip / rstrip); those in
/// <see cref="TokenizerData.SingleWordIds"/> only match where no word character (letter, digit, '_') touches them (<c>single_word</c>; the
/// neighbours are looked up within the fragment being split).
/// </summary>
internal sealed class SpecialTokens
{
    private readonly (string Text, int Id, bool Control, bool Lstrip, bool Rstrip, bool SingleWord)[] _specials;

    /// <param name="tokens">The vocabulary.</param>
    /// <param name="type">Type of a token id.</param>
    /// <param name="orderByUtf8Bytes">Rank "longest" by UTF-8 byte count (llama.cpp's SentencePiece and BPE behaviour) instead of by chars.</param>
    /// <param name="lstripIds">Tokens that absorb the whitespace to their left, or null.</param>
    /// <param name="rstripIds">Tokens that absorb the whitespace to their right, or null.</param>
    /// <param name="singleWordIds">Tokens that only match as a whole word, or null.</param>
    public SpecialTokens(
        string[] tokens, Func<int, TokenType> type, bool orderByUtf8Bytes = false, int[]? lstripIds = null, int[]? rstripIds = null, int[]? singleWordIds = null)
    {
        int Length(string text) => orderByUtf8Bytes ? Encoding.UTF8.GetByteCount(text) : text.Length;
        var lstrip = IdSet(lstripIds);
        var rstrip = IdSet(rstripIds);
        var singleWord = IdSet(singleWordIds);
        _specials = Enumerable.Range(0, tokens.Length)
            .Where(i => type(i) is TokenType.Control or TokenType.UserDefined or TokenType.Unknown && tokens[i].Length > 0)
            .Select(i => (tokens[i], i, type(i) is TokenType.Control or TokenType.Unknown, lstrip.Contains(i), rstrip.Contains(i), singleWord.Contains(i)))
            .OrderByDescending(s => Length(s.Item1))
            .ToArray();
    }

    /// <summary>The ids as a set (empty for null).</summary>
    internal static HashSet<int> IdSet(int[]? ids) => ids is null ? [] : [.. ids];

    /// <summary>Text fragments (Id = -1) and special tokens in order. Control tokens are only matched with <paramref name="parseSpecial"/>.</summary>
    public List<(string Text, int Id)> Split(string text, bool parseSpecial)
    {
        var buffer = new List<(string, int)>();
        if (text.Length > 0)
        {
            buffer.Add((text, -1));
        }

        foreach (var (specialText, specialId, control, lstrip, rstrip, singleWord) in _specials)
        {
            if (!parseSpecial && control)
            {
                continue;
            }

            var next = new List<(string, int)>(buffer.Count + 2);
            foreach (var fragment in buffer)
            {
                if (fragment.Item2 >= 0 || !fragment.Item1.Contains(specialText, StringComparison.Ordinal))
                {
                    next.Add(fragment);
                    continue;
                }

                SplitFragment(fragment.Item1, specialText, specialId, lstrip, rstrip, singleWord, next);
            }

            buffer = next;
        }

        return buffer;
    }

    private static void SplitFragment(string fragment, string specialText, int specialId, bool lstrip, bool rstrip, bool singleWord, List<(string, int)> output)
    {
        string rest = fragment;
        int from = 0;
        while (true)
        {
            int at = rest.IndexOf(specialText, from, StringComparison.Ordinal);
            if (at >= 0 && singleWord && !IsWholeWord(rest, at, at + specialText.Length))
            {
                from = at + 1;
                continue;
            }

            if (at < 0)
            {
                if (rest.Length > 0)
                {
                    output.Add((rest, -1));
                }

                return;
            }

            int before = lstrip ? TrimEndWhitespace(rest, 0, at) : at;
            if (before > 0)
            {
                output.Add((rest[..before], -1));
            }

            output.Add(("", specialId));
            int after = at + specialText.Length;
            if (rstrip)
            {
                after = SkipWhitespace(rest, after, rest.Length);
            }

            rest = rest[after..];
            from = 0;
        }
    }

    /// <summary>
    /// Whether <paramref name="text"/>[<paramref name="start"/>..<paramref name="end"/>) has no word character (a letter, digit or '_', as the
    /// Hugging Face tokenizers' <c>single_word</c> check) right before or after it.
    /// </summary>
    internal static bool IsWholeWord(string text, int start, int end)
    {
        static bool IsWord(Rune rune) => rune.Value == '_' || Rune.IsLetterOrDigit(rune);

        if (start > 0 && Rune.DecodeLastFromUtf16(text.AsSpan(0, start), out var before, out _) == System.Buffers.OperationStatus.Done && IsWord(before))
        {
            return false;
        }

        return end >= text.Length || Rune.DecodeFromUtf16(text.AsSpan(end), out var after, out _) != System.Buffers.OperationStatus.Done || !IsWord(after);
    }

    /// <summary>The end of <paramref name="text"/>[<paramref name="start"/>..<paramref name="end"/>) without its trailing whitespace.</summary>
    internal static int TrimEndWhitespace(string text, int start, int end)
    {
        while (end > start && char.IsWhiteSpace(text[end - 1]))
        {
            end--;
        }

        return end;
    }

    /// <summary>The first position at or after <paramref name="start"/> (below <paramref name="end"/>) that is not whitespace.</summary>
    internal static int SkipWhitespace(string text, int start, int end)
    {
        while (start < end && char.IsWhiteSpace(text[start]))
        {
            start++;
        }

        return start;
    }
}
