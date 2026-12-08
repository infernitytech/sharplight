using System.Text;
using UglyToad.PdfPig;
using UglyToad.PdfPig.DocumentLayoutAnalysis.TextExtractor;

namespace Sharplight.Studio.Services.Documents;

/// <summary>PDF with PdfPig (Apache-2.0): the text of every page in reading order under a <c>--- page N ---</c> line.</summary>
internal sealed class PdfDocumentFormat : IDocumentFormat
{
    /// <inheritdoc/>
    public string Name => "pdf";

    /// <inheritdoc/>
    public IReadOnlyList<string> Extensions { get; } = [".pdf"];

    /// <inheritdoc/>
    public ExtractedDocument Read(string path, CancellationToken cancellationToken)
    {
        using var document = PdfDocument.Open(path);
        var text = new StringBuilder();
        foreach (var page in document.GetPages())
        {
            cancellationToken.ThrowIfCancellationRequested();
            text.Append("--- page ").Append(page.Number).AppendLine(" ---");
            text.AppendLine(ContentOrderTextExtractor.GetText(page).Trim());
        }

        return new ExtractedDocument(Path.GetFileName(path), "application/pdf", text.ToString().Trim(), document.NumberOfPages);
    }
}
