namespace Sharplight.Tokenizers;

/// <summary>
/// Sets of special (control / unknown) tokens for <see cref="StreamingDecoder"/>'s <c>keepSpecial</c>: decoders that hide special tokens from
/// the user still have to render the ones an output parser reads, such as reasoning, tool-call or channel markers (#677).
/// </summary>
public static class SpecialTokenSets
{
    /// <summary>
    /// The special tokens whose text occurs in any of <paramref name="texts"/>, typically the chat template source (the protocol tokens it
    /// writes: turn, channel and tool-call markers) and the output parser's markers. A token the template never writes, such as an
    /// image-end token that only the image processor inserts, is not in the set.
    /// </summary>
    /// <param name="tokenizer">The model's tokenizer.</param>
    /// <param name="texts">Template sources, markers or stop strings; null and empty entries are ignored.</param>
    /// <returns>The token ids (empty when no text names a special token).</returns>
    /// <exception cref="ArgumentNullException"><paramref name="tokenizer"/> or <paramref name="texts"/> is null.</exception>
    public static IReadOnlySet<int> ReferencedBy(ITokenizer tokenizer, IEnumerable<string?> texts)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(texts);
        return Referenced(Of(tokenizer), null, [.. texts]) ?? new HashSet<int>();
    }

    /// <summary>Every special token of the vocabulary with its text (cache it: this walks the whole vocabulary).</summary>
    internal static (int Id, string Text)[] Of(ITokenizer tokenizer)
    {
        var list = new List<(int, string)>();
        for (int id = 0; id < tokenizer.VocabSize; id++)
        {
            if (tokenizer.IsSpecial(id) && tokenizer.TokenString(id) is { Length: > 0 } text)
            {
                list.Add((id, text));
            }
        }

        return [.. list];
    }

    /// <summary>
    /// <paramref name="baseSet"/> plus the tokens of <paramref name="specials"/> whose text occurs in one of <paramref name="texts"/>;
    /// <paramref name="baseSet"/> itself (possibly null) when that adds nothing.
    /// </summary>
    internal static IReadOnlySet<int>? Referenced((int Id, string Text)[] specials, IReadOnlySet<int>? baseSet, IReadOnlyList<string?> texts)
    {
        string[] sources = [.. texts.Where(t => !string.IsNullOrEmpty(t)).Select(t => t!)];
        if (sources.Length == 0)
        {
            return baseSet;
        }

        HashSet<int>? set = null;
        foreach (var (id, text) in specials)
        {
            if (baseSet?.Contains(id) == true)
            {
                continue;
            }

            foreach (string source in sources)
            {
                if (source.Contains(text, StringComparison.Ordinal))
                {
                    (set ??= baseSet is null ? [] : [.. baseSet]).Add(id);
                    break;
                }
            }
        }

        return set ?? baseSet;
    }
}
