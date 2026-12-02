using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Tokenizers;

namespace Sharplight.Architectures;

/// <summary>
/// The text preparation of Pocket TTS, as the reference package's <c>text_chunking.py</c>: characters replaced, whitespace collapsed, the first letter capitalized, sentence-final
/// punctuation ensured, and long text split into chunks of whole sentences (sub-split at commas, semicolons and colons) of at most a token budget; each chunk is spoken separately.
/// </summary>
/// <param name="tokenizer">The model's tokenizer.</param>
/// <param name="options">The model's text settings.</param>
internal sealed partial class PocketTtsText(ITokenizer tokenizer, PocketTtsTextOptions options)
{
    private const string Terminal = ".!?…";
    private const string Weak = ",;:-–—";
    private const string Closers = "\"'”’)]»";

    /// <summary>The prepared text of a chunk and the reference's guess of the frames to keep generating after the end of speech.</summary>
    /// <param name="text">The text of a chunk (or a whole request).</param>
    public (string Text, int FramesAfterEos) Prepare(string text)
    {
        text = text.Trim();
        if (options.Replacements.Count > 0)
        {
            var sb = new StringBuilder(text.Length);
            foreach (var rune in text.EnumerateRunes())
            {
                string s = rune.ToString();
                sb.Append(options.Replacements.TryGetValue(s, out var to) ? to : s);
            }

            text = string.Join(' ', sb.ToString().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
            text = SentenceMarkThenWeak().Replace(text, "$1");
        }

        if (text.Length == 0)
        {
            throw new ArgumentException("The text to speak is empty.", nameof(text));
        }

        text = text.Replace('\n', ' ').Replace('\r', ' ').Replace("  ", " ", StringComparison.Ordinal);
        if (options.RemoveSemicolons)
        {
            text = text.Replace(';', ',');
        }

        int words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length;
        int framesAfterEos = words <= 4 ? 3 : 1;
        if (options.Capitalize && !char.IsUpper(text[0]))
        {
            text = char.ToUpperInvariant(text[0]) + text[1..];
        }

        if (options.TerminalPunctuation)
        {
            text = EnsureTerminalPunctuation(text);
        }

        if (options.PadShort && text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length < 5)
        {
            text = new string(' ', 8) + text;
        }

        return (text, framesAfterEos);
    }

    /// <summary>Splits a request's text into the chunks the model speaks one at a time (<c>split_into_best_sentences</c>).</summary>
    /// <param name="text">The text.</param>
    /// <param name="maxTokens">The token budget of a chunk.</param>
    public List<string> Split(string text, int maxTokens)
    {
        string prepared = Prepare(text).Text.Trim();
        var tokens = Encode(prepared);
        var sentenceEnds = Encode(".!...?")[1..];
        var sentences = Segments(tokens, Boundaries(tokens, sentenceEnds, skipDecimalPeriods: true));
        var fallback = Encode(",;:")[1..];
        var refined = new List<(int Count, string Text)>();
        foreach (var (count, sentence) in sentences)
        {
            if (count <= maxTokens)
            {
                refined.Add((count, sentence));
                continue;
            }

            var sub = Encode(sentence.Trim());
            var parts = Segments(sub, Boundaries(sub, fallback, skipDecimalPeriods: false));
            if (parts.Count > 1)
            {
                refined.AddRange(parts);
            }
            else
            {
                refined.Add((count, sentence));
            }
        }

        var chunks = new List<string>();
        string current = "";
        int currentCount = 0;
        foreach (var (count, sentence) in refined)
        {
            if (current.Length == 0)
            {
                current = sentence;
                currentCount = count;
                continue;
            }

            if (currentCount + count > maxTokens)
            {
                chunks.Add(current.Trim());
                current = sentence;
                currentCount = count;
            }
            else
            {
                current += " " + sentence;
                currentCount += count;
            }
        }

        if (current.Length > 0)
        {
            chunks.Add(current.Trim());
        }

        return chunks;
    }

    /// <summary>The token ids of a text (no special tokens).</summary>
    /// <param name="text">The text.</param>
    public int[] Encode(string text) => tokenizer.Encode(text, addSpecial: false, parseSpecial: false);

    private static string EnsureTerminalPunctuation(string text)
    {
        string core = text.TrimEnd((Closers + " ").ToCharArray());
        string closers = text[core.Length..].Trim();
        if (core.Length == 0 || Terminal.Contains(core[^1], StringComparison.Ordinal))
        {
            return text;
        }

        if (Weak.Contains(core[^1], StringComparison.Ordinal))
        {
            return core.TrimEnd((Weak + " ").ToCharArray()) + "." + closers;
        }

        return text + ".";
    }

    // Segment starts: 0, every index after a run of boundary tokens (not after a decimal period when asked), and the end.
    private List<int> Boundaries(int[] tokens, int[] boundaryTokens, bool skipDecimalPeriods)
    {
        var set = new HashSet<int>(boundaryTokens);
        var indices = new List<int> { 0 };
        bool previous = false;
        for (int i = 0; i < tokens.Length; i++)
        {
            if (set.Contains(tokens[i]))
            {
                previous = true;
                continue;
            }

            if (previous)
            {
                if (skipDecimalPeriods && IsDecimalPeriod(tokens, i))
                {
                    previous = false;
                    continue;
                }

                indices.Add(i);
            }

            previous = false;
        }

        indices.Add(tokens.Length);
        return indices;
    }

    private bool IsDecimalPeriod(int[] tokens, int start)
    {
        string prefix = tokenizer.Decode(tokens.AsSpan(0, start));
        string suffix = tokenizer.Decode(tokens.AsSpan(start));
        return prefix.Length >= 2 && prefix[^1] == '.' && char.IsDigit(prefix[^2]) && suffix.Length > 0 && char.IsDigit(suffix[0]);
    }

    private List<(int Count, string Text)> Segments(int[] tokens, List<int> boundaries)
    {
        var segments = new List<(int, string)>();
        for (int i = 0; i + 1 < boundaries.Count; i++)
        {
            int start = boundaries[i];
            int end = boundaries[i + 1];
            segments.Add((end - start, tokenizer.Decode(tokens.AsSpan(start, end - start))));
        }

        return segments;
    }

    [GeneratedRegex(@"([.!?…])\s*[,;:]", RegexOptions.CultureInvariant)]
    private static partial Regex SentenceMarkThenWeak();
}
