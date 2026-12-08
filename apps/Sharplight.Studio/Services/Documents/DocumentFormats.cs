namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// The ordered set of <see cref="IDocumentFormat"/>s: the first format that matches a path reads it, and the file picker offers the
/// union of their extensions. The DI container builds it from every registered format (<c>AddStudioDocuments</c>).
/// </summary>
internal sealed class DocumentFormats
{
    private readonly IDocumentFormat[] _formats;

    /// <summary>Creates the set; earlier formats win when several match a path.</summary>
    public DocumentFormats(IEnumerable<IDocumentFormat> formats)
    {
        _formats = [.. formats];
        SupportedExtensions = [.. _formats.SelectMany(format => format.Extensions).Distinct(StringComparer.OrdinalIgnoreCase)];
    }

    /// <summary>The built-in formats: PDF, DOCX, HTML, Markdown, then plain text and source code.</summary>
    public static DocumentFormats BuiltIn { get; } = new(CreateBuiltIn());

    /// <summary>The formats in order.</summary>
    public IReadOnlyList<IDocumentFormat> All => _formats;

    /// <summary>Extensions offered in the file picker, in format order, without duplicates.</summary>
    public IReadOnlyList<string> SupportedExtensions { get; }

    /// <summary>New instances of the built-in formats in their order.</summary>
    public static IReadOnlyList<IDocumentFormat> CreateBuiltIn()
    {
        return [new PdfDocumentFormat(), new DocxDocumentFormat(), new HtmlDocumentFormat(), new MarkdownDocumentFormat(), new TextDocumentFormat()];
    }

    /// <summary>The first format that reads <paramref name="path"/>, or null.</summary>
    public IDocumentFormat? Find(string path)
    {
        foreach (var format in _formats)
        {
            if (format.Matches(path))
            {
                return format;
            }
        }

        return null;
    }
}
