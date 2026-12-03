using System.Text;

namespace Sharplight.Tokenizers;

/// <summary>
/// Splits text around special (control / user-defined) token strings, longest first. Tokens listed in <see cref="TokenizerData.LstripIds"/> /
/// <see cref="TokenizerData.RstripIds"/> take the whitespace next to them into the match (Hugging Face's added-token lstrip / rstrip).
/// </summary>
internal sealed class SpecialTokens
{
    private readonly (string Text, int Id, bool Control, bool Lstrip, bool Rstrip)[] _specials;

    /// <param name="tokens">The vocabulary.</param>
    /// <param name="type">Type of a token id.</param>
    /// <param name="orderByUtf8Bytes">Rank "longest" by UTF-8 byte count (llama.cpp's SentencePiece and BPE behaviour) instead of by chars.</param>
    /// <param name="lstripIds">Tokens that absorb the whitespace to their left, or null.</param>
    /// <param name="rstripIds">Tokens that absorb the whitespace to their right, or null.</param>
    public SpecialTokens(string[] tokens, Func<int, TokenType> type, bool orderByUtf8Bytes = false, int[]? lstripIds = null, int[]? rstripIds = null)
    {
        int Length(string text) => orderByUtf8Bytes ? Encoding.UTF8.GetByteCount(text) : text.Length;
        var lstrip = IdSet(lstripIds);
        var rstrip = IdSet(rstripIds);
        _specials = Enumerable.Range(0, tokens.Length)
            .Where(i => type(i) is TokenType.Control or TokenType.UserDefined or TokenType.Unknown && tokens[i].Length > 0)
            .Select(i => (tokens[i], i, type(i) is TokenType.Control or TokenType.Unknown, lstrip.Contains(i), rstrip.Contains(i)))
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

        foreach (var (specialText, specialId, control, lstrip, rstrip) in _specials)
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

                SplitFragment(fragment.Item1, specialText, specialId, lstrip, rstrip, next);
            }

            buffer = next;
        }

        return buffer;
    }

    private static void SplitFragment(string fragment, string specialText, int specialId, bool lstrip, bool rstrip, List<(string, int)> output)
    {
        string rest = fragment;
        while (true)
        {
            int at = rest.IndexOf(specialText, StringComparison.Ordinal);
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
        }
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
