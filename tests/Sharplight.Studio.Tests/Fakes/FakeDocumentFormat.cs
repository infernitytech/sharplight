using Sharplight.Studio.Services.Documents;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A document format for <c>.fake</c> files that returns a fixed text and counts its reads.</summary>
internal sealed class FakeDocumentFormat : IDocumentFormat
{
    public const string Text = "text of a fake document";

    public string Name => "fake";

    public IReadOnlyList<string> Extensions { get; init; } = [".fake"];

    public int Reads { get; private set; }

    public ExtractedDocument Read(string path, CancellationToken cancellationToken)
    {
        Reads++;
        return new ExtractedDocument(Path.GetFileName(path), "application/x-fake", Text, 7);
    }
}
