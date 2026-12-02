using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.Speech;

/// <summary>
/// Turns an answer written in Markdown into the text a speech model should read: no code blocks, link addresses, markup characters or tables. Used to speak
/// chat answers (<c>modalities: ["text", "audio"]</c> on <c>/v1/chat/completions</c>, Studio's read-aloud).
/// </summary>
public static partial class SpeakableText
{
    /// <summary>The words to speak for <paramref name="markdown"/>; empty when nothing speakable is left.</summary>
    /// <param name="markdown">An answer as shown in a chat.</param>
    public static string From(string markdown)
    {
        ArgumentNullException.ThrowIfNull(markdown);
        var text = FencedCode().Replace(markdown, " ");
        text = Image().Replace(text, "$1");
        text = Link().Replace(text, "$1");
        text = InlineCode().Replace(text, "$1");
        text = TableRule().Replace(text, "");
        text = LinePrefix().Replace(text, "");
        text = text.Replace("|", ", ", StringComparison.Ordinal);
        text = Emphasis().Replace(text, "$2");
        text = Whitespace().Replace(text, " ");
        return text.Trim();
    }

    [GeneratedRegex(@"```.*?(```|\z)", RegexOptions.Singleline)]
    private static partial Regex FencedCode();

    [GeneratedRegex(@"!\[([^\]]*)\]\([^)]*\)")]
    private static partial Regex Image();

    [GeneratedRegex(@"\[([^\]]+)\]\([^)]*\)")]
    private static partial Regex Link();

    [GeneratedRegex(@"`([^`]*)`")]
    private static partial Regex InlineCode();

    [GeneratedRegex(@"^\s*\|?[\s:|-]{3,}\|?\s*$", RegexOptions.Multiline)]
    private static partial Regex TableRule();

    [GeneratedRegex(@"^\s*(#{1,6}\s+|>\s?|[-*+]\s+|\d+[.)]\s+)", RegexOptions.Multiline)]
    private static partial Regex LinePrefix();

    [GeneratedRegex(@"(\*{1,3}|_{1,3})(\S(?:.*?\S)?)\1")]
    private static partial Regex Emphasis();

    [GeneratedRegex(@"\s+")]
    private static partial Regex Whitespace();
}

/// <summary>
/// Cuts a Markdown answer that arrives in pieces (streamed tokens) into sentences to speak one after the other, so speech can start before the answer is complete.
/// A piece ends after a sentence mark (<c>. ! ? …</c> and the full-width CJK marks) followed by white space, or at a blank line; never inside an open code fence.
/// Each piece is already passed through <see cref="SpeakableText.From"/>; pieces with nothing to speak are skipped. Not thread-safe.
/// </summary>
/// <param name="minChars">Shortest piece (in characters of Markdown) to cut at a sentence mark; shorter sentences are joined to the next ("Hi. I am…").</param>
public sealed class SpeakableSentences(int minChars = 12)
{
    private readonly StringBuilder _pending = new();
    private int _scanned;

    /// <summary>Adds the next part of the answer and returns the sentences it completed (speakable text, possibly none).</summary>
    /// <param name="delta">The text that follows what was appended before.</param>
    public IReadOnlyList<string> Append(string delta)
    {
        ArgumentNullException.ThrowIfNull(delta);
        _pending.Append(delta);
        List<string>? done = null;
        while (NextCut() is int cut)
        {
            string piece = SpeakableText.From(_pending.ToString(0, cut));
            _pending.Remove(0, cut);
            _scanned = 0;
            if (piece.Length > 0)
            {
                (done ??= []).Add(piece);
            }
        }

        return done ?? (IReadOnlyList<string>)[];
    }

    /// <summary>The speakable rest after the last <see cref="Append"/> (the answer is complete), or <see langword="null"/> when nothing is left to speak.</summary>
    public string? Flush()
    {
        string rest = SpeakableText.From(_pending.ToString());
        _pending.Clear();
        _scanned = 0;
        return rest.Length > 0 ? rest : null;
    }

    // The index after the first sentence end at or after minChars that lies outside a code fence, or null when the pending text has none yet.
    private int? NextCut()
    {
        int fences = 0;
        int length = _pending.Length;
        for (int i = 0; i < length - 1; i++)
        {
            char c = _pending[i];
            if (c == '`' && i + 2 < length && _pending[i + 1] == '`' && _pending[i + 2] == '`')
            {
                fences++;
                i += 2;
                continue;
            }

            if (i < _scanned || fences % 2 == 1)
            {
                continue;
            }

            char next = _pending[i + 1];
            bool paragraph = c == '\n' && next == '\n';
            bool sentence = (c is '.' or '!' or '?' or '…' && char.IsWhiteSpace(next)) || c is '。' or '！' or '？';
            if (paragraph || (sentence && i + 1 >= minChars))
            {
                return i + (paragraph ? 2 : 1);
            }
        }

        // Rescan only from near the end next time (a mark at the very end needs the following character).
        _scanned = Math.Max(0, length - 1);
        return null;
    }
}
