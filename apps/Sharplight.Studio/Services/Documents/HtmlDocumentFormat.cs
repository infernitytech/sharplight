using System.Text.RegularExpressions;

namespace Sharplight.Studio.Services.Documents;

/// <summary>HTML reduced to its text: scripts and styles dropped, block ends as line breaks, entities decoded.</summary>
internal sealed partial class HtmlDocumentFormat : IDocumentFormat
{
    /// <inheritdoc/>
    public string Name => "html";

    /// <inheritdoc/>
    public IReadOnlyList<string> Extensions { get; } = [".html", ".htm"];

    /// <inheritdoc/>
    public ExtractedDocument Read(string path, CancellationToken cancellationToken)
    {
        return new ExtractedDocument(Path.GetFileName(path), "text/html", ToText(DocumentText.Read(path)), null);
    }

    /// <summary>The text of an HTML document.</summary>
    public static string ToText(string html)
    {
        var withoutScripts = ScriptOrStyle().Replace(html, " ");
        var withBreaks = BlockTag().Replace(withoutScripts, "\n");
        var text = System.Net.WebUtility.HtmlDecode(AnyTag().Replace(withBreaks, ""));
        return BlankLines().Replace(text, "\n\n").Trim();
    }

    [GeneratedRegex(@"<(script|style)[^>]*>.*?</\1>", RegexOptions.Singleline | RegexOptions.IgnoreCase)]
    private static partial Regex ScriptOrStyle();

    [GeneratedRegex(@"<(br|/p|/div|/h[1-6]|/li|/tr)[^>]*>", RegexOptions.IgnoreCase)]
    private static partial Regex BlockTag();

    [GeneratedRegex(@"<[^>]+>")]
    private static partial Regex AnyTag();

    [GeneratedRegex(@"\n\s*\n\s*\n+")]
    private static partial Regex BlankLines();
}
