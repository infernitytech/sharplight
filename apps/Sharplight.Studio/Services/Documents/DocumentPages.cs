using Sharplight.Vision;

namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// The laid-out pages of a document as images: PDFs rendered by PDFium (<see cref="PdfPageRenderer"/>), word-processing documents and presentations
/// converted to PDF by LibreOffice first (<see cref="OfficePageConverter"/>, cached) and rendered the same way (#2171).
/// </summary>
internal static class DocumentPages
{
    /// <summary>Whether this machine renders the pages of <paramref name="path"/>: a PDF with PDFium, or a convertible document with PDFium and LibreOffice.</summary>
    /// <param name="path">The file.</param>
    public static bool CanRender(string path)
        => PdfPageRenderer.IsAvailable && (PdfPageRenderer.IsPdf(path) || (OfficePageConverter.IsConvertible(path) && OfficePageConverter.IsAvailable));

    /// <summary>The PDF whose pages are the document's pages: the file itself, or its cached conversion (converted when needed).</summary>
    /// <param name="path">A PDF or a convertible document.</param>
    /// <param name="cancellationToken">Stops a conversion.</param>
    /// <exception cref="NotSupportedException">The file's pages are not rendered on this machine.</exception>
    /// <exception cref="InvalidDataException">LibreOffice cannot convert the file.</exception>
    /// <exception cref="IOException">The file cannot be read, or the conversion did not finish in time.</exception>
    public static Task<string> PdfAsync(string path, CancellationToken cancellationToken)
        => PdfPageRenderer.IsPdf(path) ? Task.FromResult(path) : OfficePageConverter.ConvertAsync(path, cancellationToken);

    /// <summary>Renders one page as an image for a thumbnail or a chat model; null when the file is gone, its pages are not rendered here or the page cannot be read.</summary>
    /// <param name="path">The file.</param>
    /// <param name="page">The page number (1-based).</param>
    /// <param name="maxPixels">The longest side of the image.</param>
    public static RgbImage? TryRender(string path, int page, int maxPixels = PdfPageRenderer.MaxPixels)
    {
        if (PdfPageRenderer.IsPdf(path))
        {
            return PdfPageRenderer.TryRender(path, page, maxPixels);
        }

        return PdfPageRenderer.IsAvailable && OfficePageConverter.TryConvert(path) is { } pdf ? PdfPageRenderer.TryRender(pdf, page, maxPixels) : null;
    }
}
