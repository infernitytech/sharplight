using Sharplight.ImageCodecs;
using Sharplight.Studio.Models;
using Sharplight.Studio.ViewModels.Search;

namespace Sharplight.Studio.Tests;

/// <summary>The Search page with the real all-MiniLM-L6-v2 embedder, SPLADE and ColBERT models over a generated corpus in every supported format (skipped when a model is missing).</summary>
public sealed class SearchRealModelTests
{
    private static readonly (string Query, string Expected)[] s_questions =
    [
        ("What do cats like to do?", "cats.md"),
        ("How long should I boil the pasta?", "recipes.docx"),
        ("When is the income tax return due?", "finance.xlsx"),
        ("Which planet is the largest?", "space.pdf"),
        ("How does the lighthouse warn ships?", "harbour.pptx"),
        ("How do I reverse a list in the program?", "Reverse.cs"),
        ("Why is the ocean salty?", "ocean.html"),
    ];

    internal static void Corpus(string folder)
    {
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "cats.md"), "# Cats\nCats sleep for most of the day, purr when they are content and chase mice at night.\n\n# Dogs\nDogs bark at strangers and love long walks.\n");
        DocumentFixtures.Docx(Path.Combine(folder, "recipes.docx"), "#Pasta", "Boil the pasta in salted water for ten minutes, then drain it and add the tomato sauce.", "#Bread", "Knead the dough and let it rise for two hours.");
        DocumentFixtures.Xlsx(Path.Combine(folder, "finance.xlsx"), ("Deadlines", [["Income tax return", "due on the 15th of April"], ["Car insurance", "renew in June"]]));
        DocumentFixtures.Pdf(Path.Combine(folder, "space.pdf"), "Mercury is the smallest planet of the solar system.", "Jupiter is the largest planet and has a great red spot.");
        DocumentFixtures.Pptx(Path.Combine(folder, "harbour.pptx"), "Welcome\nAnnual meeting of the harbour board", "Lighthouse\nThe lighthouse beam and the foghorn warn ships of the rocks near the coast");
        File.WriteAllText(Path.Combine(folder, "Reverse.cs"), "static class Lists\n{\n    // Reverses the order of the items of a list in place.\n    public static void Reverse<T>(List<T> list) => list.Reverse();\n}\n");
        File.WriteAllText(Path.Combine(folder, "ocean.html"), "<html><body><h1>Oceans</h1><p>Rivers carry dissolved minerals into the sea, which is why the ocean is salty.</p></body></html>");
    }

    [Fact]
    public async Task AllMiniLm_FindsTheRightFileInEveryFormat_AndTheIndexSurvivesARestart()
    {
        string embed = RealStudioSession.Require("hf/all-MiniLM-L6-v2");
        using var session = new RealStudioSession();
        var ct = TestContext.Current.CancellationToken;
        await session.LoadAsync("minilm", embed, ModelKindCatalog.Embeddings, ct);
        string folder = Path.Combine(session.Directory, "docs");
        Corpus(folder);

        var page = new SearchPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        page.IndexCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TimeSpan.FromMinutes(3), ct);
        Assert.True(page.HasIndex);
        Assert.StartsWith("7 documents, ", page.IndexSummary, StringComparison.Ordinal);

        foreach (var mode in new[] { SearchMode.Semantic, SearchMode.Hybrid })
        {
            page.Panel.Apply(new Dictionary<string, string> { ["mode"] = mode, ["topk"] = "3" });
            foreach (var (query, expected) in s_questions)
            {
                page.Query = query;
                page.SearchCommand.Execute(null);
                await page.Queue.Items.Last().Completion.WaitAsync(TimeSpan.FromMinutes(1), ct);
                Assert.True(expected == page.Results[0].FileName, $"{mode}: '{query}' -> {page.Results[0].FileName} ({page.Results[0].Location}), expected {expected}");
            }
        }

        // Keyword search finds an exact word without the model.
        page.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Keyword });
        page.Query = "foghorn";
        page.SearchCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TimeSpan.FromMinutes(1), ct);
        Assert.Equal("harbour.pptx", page.Results[0].FileName);
        Assert.Equal("slide 2 · Lighthouse", page.Results[0].Location);
        Assert.Contains("foghorn", page.Results[0].Segments.Single(segment => segment.IsMatch).Text, StringComparison.Ordinal);

        // A restart: the stored index loads for the folder and an update with no change embeds nothing.
        var reopened = new SearchPageViewModel(session.Services, new Fakes.FakeNavigator());
        await reopened.ActivateAsync();
        reopened.SetFolder(folder);
        await reopened.StoredIndexLoad;
        Assert.Equal(page.IndexSummary, reopened.IndexSummary);
        reopened.IndexCommand.Execute(null);
        await reopened.Queue.Items.Single().Completion.WaitAsync(TimeSpan.FromMinutes(1), ct);
        var update = reopened.History.Items[0].Record.Metadata;
        Assert.Equal(("0", "0", "0"), (update["added"], update["changed"], update["removed"]));

        // One file changes: only it is embedded again, and the new text is found.
        File.WriteAllText(Path.Combine(folder, "cats.md"), "# Cats\nCats climb trees and nap in the sun.\n\n# Volcanoes\nA volcano erupts when magma rises through the crust.\n");
        reopened.IndexCommand.Execute(null);
        await reopened.Queue.Items.Last().Completion.WaitAsync(TimeSpan.FromMinutes(1), ct);
        Assert.Equal("1", reopened.History.Items[0].Record.Metadata["changed"]);
        reopened.Query = "What makes a volcano erupt?";
        reopened.SearchCommand.Execute(null);
        await reopened.Queue.Items.Last().Completion.WaitAsync(TimeSpan.FromMinutes(1), ct);
        Assert.Equal("cats.md", reopened.Results[0].FileName);
        Assert.Equal("Volcanoes", reopened.Results[0].Hit.Heading);
    }

    [Theory]
    [InlineData("colqwen2-v1.0-hf")]
    [InlineData("colpali-v1.3-hf")]
    public async Task VisualModels_FindThePageImageThatAnswersTheQuestion(string name)
    {
        string path = RealStudioSession.Require("hf/" + name);
        using var session = new RealStudioSession();
        await session.LoadAsync("visual", path, Sharplight.Models.ModelKinds.MultiVectorEmbedding, TestContext.Current.CancellationToken);
        string folder = Path.Combine(session.Directory, "docs");
        Directory.CreateDirectory(folder);
        for (int i = 0; i < 4; i++)
        {
            File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", $"visual-page-{i}.png"), Path.Combine(folder, $"page-{i}.png"));
        }

        var page = new SearchPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        page.IndexCommand.Execute(null);
        await RealStudioSession.FinishAsync(page, minutes: 30);
        Assert.Equal("4 documents, 4 passages, visual (token vectors)", page.IndexSummary);

        // The questions of the reference (make_visual_retrieval_reference.py): page i answers question i.
        string[] questions = ["Which company sent the invoice and what is the total amount?", "How much did it rain in Bergen?", "growth of solar power capacity", "When does the library open on Saturday?"];
        for (int i = 0; i < questions.Length; i++)
        {
            page.Query = questions[i];
            page.SearchCommand.Execute(null);
            await RealStudioSession.FinishAsync(page, minutes: 5);
            Assert.Equal($"page-{i}.png", page.Results[0].FileName);
        }
    }

    [Fact]
    public async Task AVisualModel_FindsThePdfPageThatAnswersTheQuestion()
    {
        Assert.SkipUnless(Services.Documents.PdfPageRenderer.IsAvailable, "PDFium is not available");
        string path = RealStudioSession.Require("hf/colqwen2-v1.0-hf");
        using var session = new RealStudioSession();
        await session.LoadAsync("visual", path, Sharplight.Models.ModelKinds.MultiVectorEmbedding, TestContext.Current.CancellationToken);
        string folder = Path.Combine(session.Directory, "docs");
        Directory.CreateDirectory(folder);

        // The four reference pages as one PDF without text (scans), each image filling an A4 page's width.
        var builder = new UglyToad.PdfPig.Writer.PdfDocumentBuilder();
        for (int i = 0; i < 4; i++)
        {
            byte[] png = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", $"visual-page-{i}.png"));
            var image = ImageCodec.Decode(png);
            var pdfPage = builder.AddPage(UglyToad.PdfPig.Content.PageSize.A4);
            double height = 595.0 * image.Height / image.Width;
            pdfPage.AddPng(png, new UglyToad.PdfPig.Core.PdfRectangle(0, 842 - height, 595, 842));
        }

        File.WriteAllBytes(Path.Combine(folder, "pages.pdf"), builder.Build());
        var page = new SearchPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        page.IndexCommand.Execute(null);
        await RealStudioSession.FinishAsync(page, minutes: 30);
        Assert.Equal("1 documents, 4 passages, visual (token vectors)", page.IndexSummary);

        string[] questions = ["Which company sent the invoice and what is the total amount?", "How much did it rain in Bergen?", "growth of solar power capacity", "When does the library open on Saturday?"];
        for (int i = 0; i < questions.Length; i++)
        {
            page.Query = questions[i];
            page.SearchCommand.Execute(null);
            await RealStudioSession.FinishAsync(page, minutes: 5);
            Assert.Equal($"page {i + 1}", page.Results[0].Location);
            Assert.True(page.Results[0].IsImage);
        }
    }

    [Theory]
    [InlineData("answerai-colbert-small-v1", Sharplight.Models.ModelKinds.MultiVectorEmbedding, " (token vectors)")]
    [InlineData("GTE-ModernColBERT-v1", Sharplight.Models.ModelKinds.MultiVectorEmbedding, " (token vectors)")]
    [InlineData("splade-cocondenser-ensembledistil", Sharplight.Models.ModelKinds.SparseEmbedding, " (sparse)")]
    public async Task RetrievalModels_FindTheRightFileInEveryFormat(string name, string kind, string suffix)
    {
        string path = RealStudioSession.Require("hf/" + name);
        using var session = new RealStudioSession();
        var ct = TestContext.Current.CancellationToken;
        await session.LoadAsync("retrieval", path, kind, ct);
        string folder = Path.Combine(session.Directory, "docs");
        Corpus(folder);

        var page = new SearchPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.HasModel);
        page.SetFolder(folder);
        page.IndexCommand.Execute(null);
        await RealStudioSession.FinishAsync(page, minutes: 10);
        Assert.EndsWith(suffix, page.IndexSummary, StringComparison.Ordinal);
        Assert.StartsWith("7 documents, ", page.IndexSummary, StringComparison.Ordinal);

        foreach (var mode in new[] { SearchMode.Semantic, SearchMode.Hybrid })
        {
            page.Panel.Apply(new Dictionary<string, string> { ["mode"] = mode, ["topk"] = "3" });
            foreach (var (query, expected) in s_questions)
            {
                page.Query = query;
                page.SearchCommand.Execute(null);
                await RealStudioSession.FinishAsync(page, minutes: 2);
                Assert.True(expected == page.Results[0].FileName, $"{name} {mode}: '{query}' -> {page.Results[0].FileName} ({page.Results[0].Location}), expected {expected}");
            }
        }

        // The stored index of the model comes back after a restart.
        var reopened = new SearchPageViewModel(session.Services, new Fakes.FakeNavigator());
        await reopened.ActivateAsync();
        reopened.SetFolder(folder);
        await reopened.StoredIndexLoad;
        Assert.Equal(page.IndexSummary, reopened.IndexSummary);
        reopened.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Semantic });
        reopened.Query = s_questions[3].Query;
        reopened.SearchCommand.Execute(null);
        await RealStudioSession.FinishAsync(reopened, minutes: 2);
        Assert.Equal(s_questions[3].Expected, reopened.Results[0].FileName);
    }

    [Fact]
    public async Task AColbertModel_ReranksTheResultsOfADenseIndex()
    {
        string embed = RealStudioSession.Require("hf/" + (Directory.Exists(Path.Combine(RealStudioSession.Home, "models", "hf", "all-MiniLM-L6-v2")) ? "all-MiniLM-L6-v2" : "Qwen3-Embedding-0.6B"));
        string colbert = RealStudioSession.Require("hf/answerai-colbert-small-v1");
        using var session = new RealStudioSession();
        var ct = TestContext.Current.CancellationToken;
        await session.LoadAsync("minilm", embed, ModelKindCatalog.Embeddings, ct);
        await session.LoadAsync("colbert", colbert, Sharplight.Models.ModelKinds.MultiVectorEmbedding, ct);
        string folder = Path.Combine(session.Directory, "docs");
        Corpus(folder);

        var page = new SearchPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        page.Picker.Select(page.Picker.Models.Single(option => option.Model.Id == "minilm").Model);
        Assert.True(page.CanRerank);
        Assert.Equal("colbert", page.Rerankers.SelectedModel?.Id);
        page.SetFolder(folder);
        page.IndexCommand.Execute(null);
        await RealStudioSession.FinishAsync(page, minutes: 5);
        page.Panel.Apply(new Dictionary<string, string> { ["rerank"] = "true", ["topk"] = "3", ["mode"] = SearchMode.Semantic });
        foreach (var (query, expected) in s_questions)
        {
            page.Query = query;
            page.SearchCommand.Execute(null);
            await RealStudioSession.FinishAsync(page, minutes: 2);
            Assert.True(expected == page.Results[0].FileName, $"rerank: '{query}' -> {page.Results[0].FileName}, expected {expected}");
            Assert.Equal("colbert", page.History.Items[0].Record.Metadata["reranker"]);
        }
    }
}
