namespace Sharplight.Studio.Services.Documents;

/// <summary>Extracts plain text from documents (PDF, DOCX, Markdown, plain text, source code, HTML; the registered <see cref="IDocumentFormat"/>s).</summary>
internal interface IDocumentExtractor
{
    /// <summary>Extensions offered in the file picker (with the leading dot).</summary>
    public IReadOnlyList<string> SupportedExtensions { get; }

    /// <summary>True when a registered format reads the file.</summary>
    public bool CanExtract(string path);

    /// <summary>Extracts the text.</summary>
    /// <exception cref="NotSupportedException">The file type is not supported.</exception>
    public Task<ExtractedDocument> ExtractAsync(string path, CancellationToken cancellationToken);
}
