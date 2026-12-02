namespace Sharplight.Architectures;

/// <summary>The text settings of a Pocket TTS model (the reference package's per-language configuration).</summary>
/// <param name="Capitalize">Capitalizes the first letter.</param>
/// <param name="TerminalPunctuation">Ensures sentence-final punctuation.</param>
/// <param name="RemoveSemicolons">Replaces semicolons with commas.</param>
/// <param name="PadShort">Puts eight spaces before texts of fewer than five words.</param>
/// <param name="Replacements">Characters replaced before anything else (from → to).</param>
internal sealed record PocketTtsTextOptions(bool Capitalize, bool TerminalPunctuation, bool RemoveSemicolons, bool PadShort, IReadOnlyDictionary<string, string> Replacements)
{
    /// <summary>The separator of the <c>text.replace</c> pairs.</summary>
    public const char PairSeparator = '\u001f';

    /// <summary>Parses the <c>text.replace</c> configuration ("from=to" pairs separated by <see cref="PairSeparator"/>).</summary>
    /// <param name="value">The configured value.</param>
    public static IReadOnlyDictionary<string, string> ParseReplacements(string value)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string pair in value.Split(PairSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            int eq = pair.IndexOf('=', 1);
            if (eq > 0)
            {
                map[pair[..eq]] = pair[(eq + 1)..];
            }
        }

        return map;
    }
}
