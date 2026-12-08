namespace Sharplight.Studio.Services.Documents;

/// <summary>Markdown, read as it is (<c>text/markdown</c>).</summary>
internal sealed class MarkdownDocumentFormat : IDocumentFormat
{
    /// <inheritdoc/>
    public string Name => "markdown";

    /// <inheritdoc/>
    public IReadOnlyList<string> Extensions { get; } = [".md", ".markdown"];

    /// <inheritdoc/>
    public ExtractedDocument Read(string path, CancellationToken cancellationToken)
    {
        return new ExtractedDocument(Path.GetFileName(path), "text/markdown", DocumentText.Read(path), null);
    }
}
