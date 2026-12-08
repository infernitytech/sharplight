namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// One document format the chat can attach as text: which files it takes (extensions for the file picker, <see cref="Matches"/> for a
/// path) and how it reads them. Formats are registered in the DI container and collected in order by <see cref="DocumentFormats"/>.
/// </summary>
internal interface IDocumentFormat
{
    /// <summary>Short name for diagnostics ("pdf", "docx", ...).</summary>
    public string Name { get; }

    /// <summary>File extensions with the leading dot, offered in the file picker.</summary>
    public IReadOnlyList<string> Extensions { get; }

    /// <summary>True when this format reads <paramref name="path"/>; by default when its extension is one of <see cref="Extensions"/> (any case).</summary>
    public bool Matches(string path)
    {
        var extension = Path.GetExtension(path);
        return extension.Length > 0 && Extensions.Contains(extension, StringComparer.OrdinalIgnoreCase);
    }

    /// <summary>Reads the document's text (synchronously; <see cref="DocumentExtractor"/> runs it off the caller's thread).</summary>
    /// <param name="path">The file.</param>
    /// <param name="cancellationToken">Cancels a long read where the format can stop.</param>
    public ExtractedDocument Read(string path, CancellationToken cancellationToken);
}
