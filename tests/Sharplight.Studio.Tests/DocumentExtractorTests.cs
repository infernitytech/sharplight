using Microsoft.Extensions.DependencyInjection;
using Sharplight.Studio.Services.Documents;
using Sharplight.Studio.Tests.Fakes;

namespace Sharplight.Studio.Tests;

/// <summary>Chat document extraction through the registered <see cref="IDocumentFormat"/>s (#2342).</summary>
public sealed class DocumentExtractorTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    [Fact]
    public async Task ARegisteredFormat_IsOfferedInThePicker_AndReadsItsFiles()
    {
        var fake = new FakeDocumentFormat();
        using var provider = new ServiceCollection().AddSingleton<IDocumentFormat>(fake).AddStudioDocuments().BuildServiceProvider();
        var extractor = provider.GetRequiredService<IDocumentExtractor>();

        Assert.Contains(".fake", extractor.SupportedExtensions);
        Assert.Contains(".pdf", extractor.SupportedExtensions);
        Assert.True(extractor.CanExtract("/any/where/notes.FAKE"));
        Assert.False(extractor.CanExtract("/any/where/notes.unknown"));

        var path = _dir.File("notes.fake");
        File.WriteAllText(path, "ignored");
        var document = await extractor.ExtractAsync(path, TestContext.Current.CancellationToken);
        Assert.Equal(("notes.fake", "application/x-fake", FakeDocumentFormat.Text, (int?)7), (document.Name, document.MediaType, document.Text, document.Pages));
        Assert.Equal(1, fake.Reads);
    }

    [Fact]
    public async Task AFormatRegisteredFirst_WinsOverABuiltInForTheSameExtension()
    {
        var fake = new FakeDocumentFormat { Extensions = [".md"] };
        using var provider = new ServiceCollection().AddSingleton<IDocumentFormat>(fake).AddStudioDocuments().BuildServiceProvider();
        var extractor = provider.GetRequiredService<IDocumentExtractor>();
        Assert.Single(extractor.SupportedExtensions, extension => extension == ".md");

        var path = _dir.File("readme.md");
        File.WriteAllText(path, "# Title");
        var document = await extractor.ExtractAsync(path, TestContext.Current.CancellationToken);
        Assert.Equal(FakeDocumentFormat.Text, document.Text);
    }

    [Fact]
    public async Task BuiltInFormats_KeepTheirMediaTypesAndText()
    {
        var extractor = new DocumentExtractor();
        var ct = TestContext.Current.CancellationToken;

        File.WriteAllText(_dir.File("guide.md"), "# Guide\nIntro.");
        File.WriteAllText(_dir.File("page.htm"), "<html><script>var x=1;</script><p>Tides &amp; waves</p><p>Wind</p></html>");
        File.WriteAllText(_dir.File("Program.cs"), "class P { }");
        File.WriteAllText(_dir.File("Dockerfile"), "FROM scratch");
        DocumentFixtures.Pdf(_dir.File("book.pdf"), "Chapter one is about harbours.", "Chapter two.");
        DocumentFixtures.Docx(_dir.File("report.docx"), "Preface paragraph.", "|Item|Cost|", "|Tea|3|");

        var markdown = await extractor.ExtractAsync(_dir.File("guide.md"), ct);
        Assert.Equal(("text/markdown", "# Guide\nIntro."), (markdown.MediaType, markdown.Text));
        var html = await extractor.ExtractAsync(_dir.File("page.htm"), ct);
        Assert.Equal(("text/html", "Tides & waves\nWind"), (html.MediaType, html.Text));
        Assert.Equal("text/plain", (await extractor.ExtractAsync(_dir.File("Program.cs"), ct)).MediaType);
        Assert.Equal("FROM scratch", (await extractor.ExtractAsync(_dir.File("Dockerfile"), ct)).Text);
        var pdf = await extractor.ExtractAsync(_dir.File("book.pdf"), ct);
        Assert.Equal(("application/pdf", 2), (pdf.MediaType, pdf.Pages));
        Assert.StartsWith("--- page 1 ---", pdf.Text, StringComparison.Ordinal);
        Assert.Contains("harbours", pdf.Text, StringComparison.Ordinal);
        var docx = await extractor.ExtractAsync(_dir.File("report.docx"), ct);
        Assert.Contains("Preface paragraph.", docx.Text, StringComparison.Ordinal);
        Assert.Contains("| Tea | 3 |", docx.Text, StringComparison.Ordinal);

        Assert.False(extractor.CanExtract(_dir.File("photo.png")));
        await Assert.ThrowsAsync<NotSupportedException>(() => extractor.ExtractAsync(_dir.File("photo.png"), ct));
        Assert.Equal([".pdf", ".docx", ".html", ".htm", ".md", ".markdown"], extractor.SupportedExtensions.Take(6));
        Assert.Contains(".cs", extractor.SupportedExtensions);
    }
}
