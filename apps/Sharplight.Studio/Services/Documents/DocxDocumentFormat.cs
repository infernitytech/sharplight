using System.Text;
using DocumentFormat.OpenXml.Packaging;
using DocumentFormat.OpenXml.Wordprocessing;

namespace Sharplight.Studio.Services.Documents;

/// <summary>DOCX with the Open XML SDK (MIT): the body's paragraphs, tables as <c>| a | b |</c> rows.</summary>
internal sealed class DocxDocumentFormat : IDocumentFormat
{
    /// <inheritdoc/>
    public string Name => "docx";

    /// <inheritdoc/>
    public IReadOnlyList<string> Extensions { get; } = [".docx"];

    /// <inheritdoc/>
    public ExtractedDocument Read(string path, CancellationToken cancellationToken)
    {
        return new ExtractedDocument(Path.GetFileName(path), "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ReadText(path), null);
    }

    private static string ReadText(string path)
    {
        using var document = WordprocessingDocument.Open(path, isEditable: false);
        var body = document.MainDocumentPart?.Document?.Body;
        if (body is null)
        {
            return "";
        }

        var text = new StringBuilder();
        foreach (var element in body.ChildElements)
        {
            switch (element)
            {
                case Paragraph paragraph:
                    text.AppendLine(paragraph.InnerText);
                    break;
                case Table table:
                    foreach (var row in table.Elements<TableRow>())
                    {
                        text.AppendLine("| " + string.Join(" | ", row.Elements<TableCell>().Select(cell => cell.InnerText.Trim())) + " |");
                    }

                    text.AppendLine();
                    break;
            }
        }

        return text.ToString().Trim();
    }
}
