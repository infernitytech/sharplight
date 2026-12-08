namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// <see cref="IDocumentExtractor"/> over <see cref="DocumentFormats"/>: the first format that matches a path reads it, off the caller's thread.
/// </summary>
internal sealed class DocumentExtractor : IDocumentExtractor
{
    private readonly DocumentFormats _formats;

    /// <summary>Creates an extractor over the built-in formats.</summary>
    public DocumentExtractor()
        : this(DocumentFormats.BuiltIn)
    {
    }

    /// <summary>Creates an extractor over <paramref name="formats"/>.</summary>
    public DocumentExtractor(DocumentFormats formats)
    {
        _formats = formats;
    }

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedExtensions => _formats.SupportedExtensions;

    /// <inheritdoc/>
    public bool CanExtract(string path) => _formats.Find(path) is not null;

    /// <inheritdoc/>
    public Task<ExtractedDocument> ExtractAsync(string path, CancellationToken cancellationToken)
    {
        var format = _formats.Find(path) ?? throw new NotSupportedException($"'{Path.GetFileName(path)}' is not a supported document type.");
        return Task.Run(() => format.Read(path, cancellationToken), cancellationToken);
    }
}
