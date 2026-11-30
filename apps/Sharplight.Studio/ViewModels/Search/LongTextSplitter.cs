namespace Sharplight.Studio.ViewModels.Search;

/// <summary>
/// Cuts a passage that is longer than a model's input into pieces that fit (halving at the whitespace nearest the middle), so sparse and
/// late-interaction models see the whole passage instead of its truncated start.
/// </summary>
internal static class LongTextSplitter
{
    /// <summary>The pieces of <paramref name="text"/>, in order; the text itself when it fits.</summary>
    /// <param name="text">The passage.</param>
    /// <param name="tokens">Tokens the model's input of a text has (special tokens included, at most the limit when truncated).</param>
    /// <param name="limit">The model's longest input in tokens: a text with fewer tokens fits.</param>
    /// <param name="maxPieces">The most pieces; the last ones are truncated by the model when the text is longer still.</param>
    public static IReadOnlyList<string> Split(string text, Func<string, int> tokens, int limit, int maxPieces = 16)
    {
        var pieces = new List<string>();
        Add(text, tokens, limit, Math.Max(1, maxPieces), pieces);
        return pieces;
    }

    private static void Add(string text, Func<string, int> tokens, int limit, int budget, List<string> pieces)
    {
        if (budget <= 1 || text.Length < 2 || tokens(text) < limit)
        {
            pieces.Add(text);
            return;
        }

        int cut = Cut(text);
        Add(text[..cut].TrimEnd(), tokens, limit, budget / 2, pieces);
        Add(text[cut..].TrimStart(), tokens, limit, budget - budget / 2, pieces);
    }

    /// <summary>The whitespace position nearest the middle, else the middle.</summary>
    private static int Cut(string text)
    {
        int middle = text.Length / 2;
        for (int distance = 0; distance < middle; distance++)
        {
            if (char.IsWhiteSpace(text[middle - distance]))
            {
                return Math.Max(1, middle - distance);
            }

            if (middle + distance < text.Length && char.IsWhiteSpace(text[middle + distance]))
            {
                return middle + distance;
            }
        }

        return middle;
    }
}
