using System.Globalization;
using System.Text;
using Sharplight.Tokenizers;
using Sharplight.Text;

namespace Sharplight.Llm.Classification;

/// <summary>
/// Character offsets of a text's tokens, found by locating every token's decoded text in the input in order. Matching ignores case and
/// combining marks (uncased WordPiece vocabularies lowercase and strip accents) and the word-start markers of the vocabularies (<c>##</c>,
/// <c>▁</c>, byte-level <c>Ġ</c>, which <see cref="ITokenizer.Decode"/> turns into spaces). Tokens without text of their own (unknown
/// tokens, byte pieces of one character) share the span between their neighbours.
/// </summary>
internal static class TokenOffsets
{
    /// <summary>The [start, end) character span of every token of <paramref name="tokens"/> (the encoding of <paramref name="text"/> without special tokens).</summary>
    public static (int Start, int End)[] Find(string text, ReadOnlySpan<int> tokens, ITokenizer tokenizer)
    {
        var (normalized, origin) = Normalize(text);
        var spans = new (int Start, int End)[tokens.Length];
        int cursor = 0;            // in normalized characters
        int pendingFrom = -1;      // first token of a run without a match
        for (int i = 0; i < tokens.Length; i++)
        {
            string piece = tokenizer.IsSpecial(tokens[i]) ? "" : Normalize(tokenizer.Decode([tokens[i]]).Trim()).Text;
            if (piece.StartsWith("##", StringComparison.Ordinal) && piece.Length > 2)
            {
                piece = piece[2..];
            }

            int at = piece.Length == 0 || piece.Contains('�', StringComparison.Ordinal) ? -1 : normalized.IndexOf(piece, cursor, StringComparison.Ordinal);
            if (at < 0)
            {
                if (pendingFrom < 0)
                {
                    pendingFrom = i;
                }

                continue;
            }

            if (pendingFrom >= 0)
            {
                FillGap(pendingFrom, i, cursor, at);
                pendingFrom = -1;
            }

            spans[i] = (origin[at], origin[at + piece.Length - 1] + 1);
            cursor = at + piece.Length;
        }

        if (pendingFrom >= 0)
        {
            FillGap(pendingFrom, tokens.Length, cursor, normalized.Length);
        }

        return spans;

        void FillGap(int first, int last, int from, int to)
        {
            while (from < to && char.IsWhiteSpace(normalized[from]))
            {
                from++;
            }

            while (to > from && char.IsWhiteSpace(normalized[to - 1]))
            {
                to--;
            }

            int start = from < normalized.Length ? origin[from] : text.Length;
            int end = to > from ? origin[to - 1] + 1 : start;
            for (int j = first; j < last; j++)
            {
                spans[j] = (start, end);
            }
        }
    }

    // Lowercased, decomposed and without combining marks, with the source index of every character.
    private static (string Text, int[] Origin) Normalize(string text)
    {
        var sb = new StringBuilder(text.Length);
        var origin = new List<int>(text.Length);
        for (int i = 0; i < text.Length; i++)
        {
            string decomposed = char.IsSurrogate(text[i]) ? text[i].ToString() : UnicodeNormalizer.Normalize(text[i].ToString(), NormalizationForm.FormD);
            foreach (char c in decomposed)
            {
                if (CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.NonSpacingMark)
                {
                    continue;
                }

                sb.Append(char.ToLowerInvariant(c));
                origin.Add(i);
            }
        }

        return (sb.ToString(), [.. origin]);
    }
}
