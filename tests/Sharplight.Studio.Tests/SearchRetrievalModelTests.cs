using System.Globalization;
using Sharplight.Embeddings;
using Sharplight.ImageCodecs;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Documents;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Search;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Search;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>The Search page with SPLADE (sparse) and ColBERT (late-interaction) models over fakes, their index store and the kind detection.</summary>
public sealed class SearchRetrievalModelTests
{
    private static string Documents(TestServices services)
    {
        string folder = Path.Combine(services.Directory, "docs");
        Directory.CreateDirectory(Path.Combine(folder, "sub"));
        File.WriteAllText(Path.Combine(folder, "pets.md"), "The cat sleeps. The dog barks. A cat and a cat and another cat.");
        File.WriteAllText(Path.Combine(folder, "sub", "sea.txt"), "The ship left the harbour. The ship engine roared.");
        File.WriteAllText(Path.Combine(folder, "money.txt"), "Tax tax tax. Pay your tax.");
        return folder;
    }

    private static async Task RunAsync(SearchPageViewModel page, System.Windows.Input.ICommand command)
    {
        command.Execute(null);
        var item = page.Queue.Items.Last();
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.True(item.Status == ViewModels.Inference.RunStatus.Completed, item.Detail + item.StatusText);
    }

    [Fact]
    public async Task ASparseModel_IndexesSparseVectors_SearchesThemByDotProduct_AndTheStoredIndexComesBack()
    {
        using var services = new TestServices();
        var splade = new FakeSparseEmbedder();
        services.Runtime.Add(new FakeModel("fake-splade") { Kind = ModelKinds.SparseEmbedding, Clients = { [typeof(ISparseEmbedder)] = splade } });
        var page = new SearchPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.HasModel);
        page.SetFolder(Documents(services));
        await RunAsync(page, page.IndexCommand);
        Assert.Equal("3 documents, 3 passages, fake-splade (sparse)", page.IndexSummary);

        page.Query = "where is the ship engine";
        await RunAsync(page, page.SearchCommand);
        Assert.Single(page.Results);   // the inverted index leaves out passages that share no term
        Assert.Equal(Path.Combine("sub", "sea.txt"), page.Results[0].FileName);
        Assert.Equal(3, page.Results[0].Hit.Score, 3);   // ship 2 × 1 + engine 1 × 1

        // The expansion term finds the cat passage; hybrid fuses it with BM25.
        page.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Hybrid });
        page.Query = "kitten";
        await RunAsync(page, page.SearchCommand);
        Assert.Equal("pets.md", page.Results[0].FileName);

        // A restart: the stored sparse index loads and searches without encoding a passage again.
        splade.Texts.Clear();
        var reopened = new SearchPageViewModel(services.Services, new FakeNavigator());
        await reopened.ActivateAsync();
        reopened.SetFolder(page.FolderPath);
        await reopened.StoredIndexLoad;
        Assert.Equal(page.IndexSummary, reopened.IndexSummary);
        reopened.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Semantic });
        reopened.Query = "tax";
        await RunAsync(reopened, reopened.SearchCommand);
        Assert.Equal("money.txt", reopened.Results[0].FileName);
        Assert.Equal(4, reopened.Results[0].Hit.Score, 2);
        Assert.Equal(["tax"], splade.Texts);
    }

    [Fact]
    public async Task ALateInteractionModel_IndexesTokenVectors_SearchesByMaxSim_AndSeesTheWholeOfLongPassages()
    {
        using var services = new TestServices();
        var colbert = new FakeMultiVectorEmbedder { DocumentLength = 8 };
        services.Runtime.Add(new FakeModel("fake-colbert") { Kind = ModelKinds.MultiVectorEmbedding, Clients = { [typeof(IMultiVectorEmbedder)] = colbert } });
        string folder = Documents(services);
        File.WriteAllText(Path.Combine(folder, "long.txt"), "one two three four five six seven eight nine ten eleven twelve volcano");
        var page = new SearchPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        await RunAsync(page, page.IndexCommand);
        Assert.Equal("4 documents, 4 passages, fake-colbert (token vectors)", page.IndexSummary);
        Assert.All(colbert.Documents, document => Assert.True(colbert.Tokenizer.Encode(document).Length + 1 < colbert.DocumentLength, document));

        page.Query = "ship engine";
        await RunAsync(page, page.SearchCommand);
        Assert.Equal(Path.Combine("sub", "sea.txt"), page.Results[0].FileName);
        Assert.Equal(1, page.Results[0].Hit.Score, 3);   // both query words find their vector: mean best cosine 1

        // The last word of a passage longer than the document length is found (the passage was encoded in pieces).
        page.Query = "volcano";
        await RunAsync(page, page.SearchCommand);
        Assert.Equal("long.txt", page.Results[0].FileName);

        var reopened = new SearchPageViewModel(services.Services, new FakeNavigator());
        await reopened.ActivateAsync();
        reopened.SetFolder(folder);
        await reopened.StoredIndexLoad;
        Assert.Equal(page.IndexSummary, reopened.IndexSummary);
        reopened.Query = "volcano";
        await RunAsync(reopened, reopened.SearchCommand);
        Assert.Equal("long.txt", reopened.Results[0].FileName);
    }

    [Fact]
    public async Task AVisualModel_IndexesImageFilesToo_AndOtherModelsDoNot()
    {
        using var services = new TestServices();
        var colpali = new FakeVisualDocumentEmbedder();
        services.Runtime.Add(new FakeModel("fake-colpali") { Kind = ModelKinds.MultiVectorEmbedding, Clients = { [typeof(IMultiVectorEmbedder)] = colpali } });
        string folder = Documents(services);
        string scan = Path.Combine(folder, "sub", "scan.png");
        Page(scan, topic: 5);   // a page about volcanoes
        Page(Path.Combine(folder, "wide.png"), topic: 0, width: 300);   // the model refuses it
        File.WriteAllText(Path.Combine(folder, "broken.png"), "no image");
        var page = new SearchPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        await RunAsync(page, page.IndexCommand);
        Assert.Equal("4 documents, 4 passages, fake-colpali (token vectors)", page.IndexSummary);
        Assert.Equal("2", page.History.Items[0].Record.Metadata["unreadable"]);
        Assert.Equal(1, colpali.Images);

        page.Query = "volcano";
        await RunAsync(page, page.SearchCommand);
        var hit = page.Results[0];
        Assert.Equal(Path.Combine("sub", "scan.png"), hit.FileName);
        Assert.Equal("scan.png", hit.Text);
        Assert.True(hit.IsImage);
        Assert.False(page.Results[1].IsImage);
        await hit.LoadThumbnailAsync(action => action());
        Assert.Equal(File.ReadAllBytes(scan), hit.Thumbnail);

        // Every vector of the page is kept (more than a text passage may have), and the stored index brings them back.
        var stored = SearchIndexStore.Load(SearchIndexStore.PathFor(services.Services.Pages.DirectoryFor("search"), folder))!;
        var chunk = stored.Chunks.Single(candidate => candidate.IsImage);
        Assert.Equal(FakeVisualDocumentEmbedder.Rows * colpali.Dimensions, chunk.Tokens!.Length);
        Assert.True(FakeVisualDocumentEmbedder.Rows > LateInteractionSearchEncoder.MaxVectors);
        Assert.Equal((Half)1, chunk.Tokens[5]);

        // An update keeps the unchanged page and encodes the changed one; the file name is found by keyword.
        await RunAsync(page, page.IndexCommand);
        Assert.Equal(1, colpali.Images);
        Page(scan, topic: 4, width: 9);
        await RunAsync(page, page.IndexCommand);
        Assert.Equal(2, colpali.Images);
        page.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Keyword });
        page.Query = "scan";
        await RunAsync(page, page.SearchCommand);
        Assert.True(Assert.Single(page.Results).IsImage);

        // A text reranker orders the text passages; the page keeps its place.
        services.Runtime.Add(new FakeModel("fake-rerank") { Kind = ModelKindCatalog.Reranker, Reranker = new FakeTextReranker() });
        page.Rerankers.SelectedModel = page.Rerankers.Models.Single(model => model.Id == "fake-rerank");
        page.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Semantic, ["rerank"] = "true" });
        page.Query = "tax cat";
        await RunAsync(page, page.SearchCommand);
        Assert.Equal(4, page.Results.Count);
        Assert.Contains(page.Results, result => result.IsImage);
        var texts = page.Results.Where(result => !result.IsImage).Select(result => result.Hit.Score).ToList();
        Assert.Equal(texts.OrderDescending(), texts);

        // A text-only model leaves images alone.
        using var plain = new TestServices();
        plain.Runtime.Add(new FakeModel("fake-colbert") { Kind = ModelKinds.MultiVectorEmbedding, Clients = { [typeof(IMultiVectorEmbedder)] = new FakeMultiVectorEmbedder() } });
        var other = new SearchPageViewModel(plain.Services, new FakeNavigator());
        await other.ActivateAsync();
        other.SetFolder(folder);
        await RunAsync(other, other.IndexCommand);
        Assert.Equal("3 documents, 3 passages, fake-colbert (token vectors)", other.IndexSummary);

        static void Page(string path, byte topic, int width = 8)
            => File.WriteAllBytes(path, PngCodec.Encode(new RgbImage(width, 2, Enumerable.Repeat(topic, width * 2 * 3).ToArray())).ToArray());
    }

    [Fact]
    public async Task Ask_AttachesPageImages_ForVisionChatModels_AndNamesThemToOthers()
    {
        using var services = new TestServices();
        services.Runtime.Add(new FakeModel("fake-colpali") { Kind = ModelKinds.MultiVectorEmbedding, Clients = { [typeof(IMultiVectorEmbedder)] = new FakeVisualDocumentEmbedder() } });
        string folder = Documents(services);
        string scan = Path.Combine(folder, "scan.png");
        byte[] png = PngCodec.Encode(new RgbImage(8, 2, Enumerable.Repeat((byte)5, 8 * 2 * 3).ToArray())).ToArray();
        File.WriteAllBytes(scan, png);
        var page = new SearchPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        await RunAsync(page, page.IndexCommand);
        page.Query = "volcano";

        var text = await AskAsync("fake-text", ModelCapabilities.Chat);
        Assert.False(text.HasImages);
        Assert.Contains("[1] scan.png\n" + AnswerPrompt.ImagePlaceholder, text.Messages[^1].Text, StringComparison.Ordinal);
        Assert.DoesNotContain("attached", text.Messages[0].Text, StringComparison.Ordinal);
        Assert.False(page.History.Items[0].Record.Metadata.ContainsKey("page images read"));

        var vision = await AskAsync("fake-vision", ModelCapabilities.Chat | ModelCapabilities.Vision);
        Assert.Empty(vision.Messages[0].Images);
        var image = Assert.Single(vision.Messages[^1].Images);
        Assert.Equal("image/png", image.MediaType);
        Assert.Equal(ImageCodec.Decode(png).Rgb, ImageCodec.Decode(image.Data).Rgb);
        Assert.Contains("[1] scan.png\n(a page image: attached image 1)\n\n[2] ", vision.Messages[^1].Text, StringComparison.Ordinal);
        Assert.Contains("attached", vision.Messages[0].Text, StringComparison.Ordinal);
        Assert.Equal("1", page.History.Items[0].Record.Metadata["page images read"]);
        Assert.Equal("scan.png", Assert.Single(page.AnswerCitations).FileName);

        // More tokens than the context, an image the model refuses, and a page that is gone: the placeholder.
        Assert.False((await AskAsync("fake-large", ModelCapabilities.Chat | ModelCapabilities.Vision, 1 << 24)).HasImages);
        Assert.False((await AskAsync("fake-refusing", ModelCapabilities.Chat | ModelCapabilities.Vision, null)).HasImages);
        File.Delete(scan);
        var gone = await AskAsync("fake-gone", ModelCapabilities.Chat | ModelCapabilities.Vision);
        Assert.False(gone.HasImages);
        Assert.Contains(AnswerPrompt.ImagePlaceholder, gone.Messages[^1].Text, StringComparison.Ordinal);

        async Task<Services.Runtime.ChatInput> AskAsync(string id, ModelCapabilities capabilities, int? imageTokens = 100)
        {
            var chat = new FakeModel(id, capabilities) { ImageTokens = imageTokens };
            chat.Script.Clear();
            chat.Script.Add(Services.Runtime.ChatStreamUpdate.Content("It erupts [1]."));
            chat.Script.Add(Services.Runtime.ChatStreamUpdate.Finished(new MessageStats()));
            services.Runtime.Add(chat);
            page.ChatModels.SelectedModel = page.ChatModels.Models.Single(model => model.Id == id);
            await RunAsync(page, page.AskCommand);
            return Assert.Single(chat.Inputs);
        }
    }

    [Fact]
    public void AnswerPrompt_NumbersImagesLikePassages_WithinTheBudgetAndTheImageLimit()
    {
        static Services.Runtime.ImageContent Image(byte id) => new([id], "image/png");
        static int Count(string text) => text.Length / 4;
        var (input, used) = AnswerPrompt.Build("q", [new("a.png", AnswerPrompt.ImagePlaceholder, Image(1), 5000), new("b.txt", "words"), new("c.png", AnswerPrompt.ImagePlaceholder, Image(2), 1000), new("d.png", AnswerPrompt.ImagePlaceholder, Image(3), 1000)], 4096, Count);
        Assert.Equal(4, used);
        Assert.Equal([2, 3], input.Messages[^1].Images.Select(image => image.Data[0]));
        string text = input.Messages[^1].Text;
        Assert.Contains("[1] a.png\n" + AnswerPrompt.ImagePlaceholder, text, StringComparison.Ordinal);
        Assert.Contains("[2] b.txt\nwords", text, StringComparison.Ordinal);
        Assert.Contains("[3] c.png\n(a page image: attached image 1)", text, StringComparison.Ordinal);
        Assert.Contains("[4] d.png\n(a page image: attached image 2)", text, StringComparison.Ordinal);

        (input, used) = AnswerPrompt.Build("q", [.. Enumerable.Range(0, AnswerPrompt.MaxImages + 2).Select(i => new AnswerPassage($"{i}.png", AnswerPrompt.ImagePlaceholder, Image((byte)i), 10))], 4096, Count);
        Assert.Equal(AnswerPrompt.MaxImages + 2, used);
        Assert.Equal(AnswerPrompt.MaxImages, input.Messages[^1].Images.Count);
    }

    [Fact]
    public async Task AColbertModel_IsOfferedAsReranker_AndReranksByMaxSim()
    {
        using var services = new TestServices();
        var embedder = new FakeTextEmbedder();
        services.Runtime.Add(new FakeModel("fake-embed") { Kind = ModelKindCatalog.Embeddings, Embedder = embedder });
        var colbert = new FakeMultiVectorEmbedder();
        var page = new SearchPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.False(page.CanRerank);
        services.Runtime.Add(new FakeModel("fake-colbert") { Kind = ModelKinds.MultiVectorEmbedding, Reranker = colbert, Clients = { [typeof(IMultiVectorEmbedder)] = colbert } });
        Assert.True(page.CanRerank);
        Assert.Equal("fake-embed", page.SelectedModel?.Id);

        page.SetFolder(Documents(services));
        await RunAsync(page, page.IndexCommand);
        page.Panel.Apply(new Dictionary<string, string> { ["rerank"] = "true", ["topk"] = "1" });
        page.Query = "cat";
        await RunAsync(page, page.SearchCommand);
        Assert.Equal(["cat"], colbert.Reranked);
        Assert.Equal("pets.md", Assert.Single(page.Results).FileName);
        Assert.Equal("fake-colbert", page.History.Items[0].Record.Metadata["reranker"]);
    }

    [Fact]
    public void TheStore_KeepsSparseAndTokenVectors()
    {
        using var services = new TestServices();
        string folder = Path.Combine(services.Directory, "d");
        string file = Path.Combine(services.Directory, "i.slsx");
        var sparse = new SearchIndex(folder, "s", 1, [new IndexedChunk(Path.Combine(folder, "a.txt"), 0, "a", []) { Sparse = new SparseVector([3, 70000], [0.5f, 2.25f]) }])
        {
            Files = [new IndexedFile("a.txt", 1, 2, "h")],
            Vectors = IndexVectors.Sparse,
        };
        SearchIndexStore.Save(file, sparse);
        var loaded = SearchIndexStore.Load(file)!;
        Assert.Equal(IndexVectors.Sparse, loaded.Vectors);
        Assert.Equal([3, 70000], loaded.Chunks[0].Sparse!.Indices.ToArray());
        Assert.Equal([0.5f, 2.25f], loaded.Chunks[0].Sparse!.Values.ToArray());

        Half[] tokens = [(Half)1, (Half)0, (Half)0.5f, (Half)(-0.25f), (Half)0, (Half)1];
        var multi = sparse with { Chunks = [new IndexedChunk(Path.Combine(folder, "a.txt"), 0, "a", []) { Tokens = tokens }], Vectors = IndexVectors.MultiVector, TokenDimensions = 3 };
        SearchIndexStore.Save(file, multi);
        loaded = SearchIndexStore.Load(file)!;
        Assert.Equal((IndexVectors.MultiVector, 3), (loaded.Vectors, loaded.TokenDimensions));
        Assert.Equal(tokens, loaded.Chunks[0].Tokens);
        Assert.Equal(Path.Combine(folder, "a.txt"), loaded.Chunks[0].File);
    }

    [Fact]
    public void TheStore_StillReadsVersion1Indexes()
    {
        using var services = new TestServices();
        string file = Path.Combine(services.Directory, "v1.slsx");
        using (var writer = new BinaryWriter(File.Create(file), System.Text.Encoding.UTF8))
        {
            writer.Write(0x58534C53);
            writer.Write(1);
            writer.Write("/d");
            writer.Write("m");
            writer.Write(1000);
            writer.Write(150);
            writer.Write(2);   // dimensions
            writer.Write(1);
            writer.Write("a.txt");
            writer.Write(1L);
            writer.Write(2L);
            writer.Write("h");
            writer.Write("");
            writer.Write(1);
            writer.Write(0);
            writer.Write(0);
            writer.Write(0);
            writer.Write(0);
            writer.Write("");
            writer.Write("text");
            writer.Write((Half)3);
            writer.Write((Half)4);
        }

        var loaded = SearchIndexStore.Load(file)!;
        Assert.Equal(IndexVectors.Dense, loaded.Vectors);
        Assert.Equal([0.6f, 0.8f], loaded.Chunks[0].Vector);
    }

    [Fact]
    public void PdfPageRenderer_RendersPagesOnWhite_AtThePageSize()
    {
        Assert.SkipUnless(PdfPageRenderer.IsAvailable, "PDFium is not available");
        using var services = new TestServices();
        string pdf = Path.Combine(services.Directory, "two.pdf");
        DocumentFixtures.Pdf(pdf, "Volcano eruptions", "Tax returns");
        using (var document = PdfPageRenderer.Open(pdf))
        {
            Assert.Equal(2, document.PageCount);
            var page = document.Render(0);

            // A4 (595 x 842 points) at 150 dpi.
            Assert.Equal((1240, 1754), (page.Width, page.Height));
            Assert.Equal([255, 255, 255], page.Rgb[..3].ToArray());
            Assert.Contains(page.Rgb.ToArray(), value => value < 128);   // the text
            var small = document.Render(1, maxPixels: 100);
            Assert.Equal(100, small.Height);
        }

        Assert.Null(PdfPageRenderer.TryRender(pdf, 3));
        File.WriteAllText(Path.Combine(services.Directory, "broken.pdf"), "no pdf");
        Assert.Null(PdfPageRenderer.TryRender(Path.Combine(services.Directory, "broken.pdf"), 1));
        Assert.Throws<InvalidDataException>(() => PdfPageRenderer.Open(Path.Combine(services.Directory, "broken.pdf")));
    }

    [Fact]
    public void PdfPageRenderer_RendersThePdfCheckPage()
    {
        // The page `sharplight-studio --pdf-check` renders in the published app (#720).
        Assert.SkipUnless(PdfPageRenderer.IsAvailable, "PDFium is not available");
        Assert.Null(PdfCheckCommand.RenderProblem(out int width, out int height));
        Assert.Equal((417, 208), (width, height));
    }

    [Fact]
    public async Task AVisualModel_IndexesPdfPagesAsImages_WithTheirTextAndAThumbnail()
    {
        Assert.SkipUnless(PdfPageRenderer.IsAvailable, "PDFium is not available");
        using var services = new TestServices();
        var colpali = new FakeVisualDocumentEmbedder();
        services.Runtime.Add(new FakeModel("fake-colpali") { Kind = ModelKinds.MultiVectorEmbedding, Clients = { [typeof(IMultiVectorEmbedder)] = colpali } });
        string folder = Path.Combine(services.Directory, "docs");
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "pets.md"), "The cat sleeps. The dog barks.");
        string pdf = Path.Combine(folder, "report.pdf");
        DocumentFixtures.Pdf(pdf, "Volcano eruptions", "Tax returns", "");
        var page = new SearchPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        await RunAsync(page, page.IndexCommand);
        Assert.Equal("2 documents, 4 passages, fake-colpali (token vectors)", page.IndexSummary);
        Assert.Equal(3, colpali.Images);

        string store = SearchIndexStore.PathFor(services.Services.Pages.DirectoryFor("search"), folder);
        var stored = SearchIndexStore.Load(store)!;
        var pages = stored.Chunks.Where(chunk => chunk.IsPageImage).ToList();
        Assert.Equal([1, 2, 3], pages.Select(chunk => chunk.Page));
        Assert.Equal(["Volcano eruptions", "Tax returns", "report.pdf"], pages.Select(chunk => chunk.Text));
        Assert.All(pages, chunk => Assert.True(chunk.IsImage));
        Assert.Equal(FakeVisualDocumentEmbedder.Rows * colpali.Dimensions, pages[0].Tokens!.Length);

        // The page's text is found by keyword; the hit is an image with the page as its place and a rendered thumbnail.
        page.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Keyword });
        page.Query = "volcano";
        await RunAsync(page, page.SearchCommand);
        var hit = Assert.Single(page.Results);
        Assert.True(hit.IsImage);
        Assert.True(hit.Hit.PageImage);
        Assert.Equal("page 1", hit.Location);
        await hit.LoadThumbnailAsync(action => action());
        var thumbnail = ImageFiles.Decode(hit.Thumbnail!);
        Assert.Equal(2 * SearchResultViewModel.ThumbnailWidth, thumbnail.Height);

        // Unchanged pages are kept.
        await RunAsync(page, page.IndexCommand);
        Assert.Equal(3, colpali.Images);

        // An index that holds the PDF as text (written before version 3, or without PDFium) renders it on the next update.
        var asText = stored with
        {
            Chunks = [.. stored.Chunks.Where(chunk => !chunk.IsPageImage), new IndexedChunk(pdf, 0, "Volcano eruptions", [], 1) { Tokens = pages[0].Tokens }],
        };
        SearchIndexStore.Save(store, asText);
        var reopened = new SearchPageViewModel(services.Services, new FakeNavigator());
        await reopened.ActivateAsync();
        reopened.SetFolder(folder);
        await reopened.StoredIndexLoad;
        await RunAsync(reopened, reopened.IndexCommand);
        Assert.Equal(6, colpali.Images);
        Assert.Equal(3, SearchIndexStore.Load(store)!.Chunks.Count(chunk => chunk.IsPageImage));
    }

    [Fact]
    public async Task AVisualModel_IndexesPresentationAndDocumentPagesAsImages_ThroughLibreOffice()
    {
        Assert.SkipUnless(PdfPageRenderer.IsAvailable, "PDFium is not available");
        Assert.SkipUnless(OfficePageConverter.IsAvailable, "LibreOffice is not installed");
        using var services = new TestServices();
        // Not the user's cache folder (the default is the storage layout of the process).
        using var pages = new PageCache(Path.Combine(services.Directory, "pages"));
        var colpali = new FakeVisualDocumentEmbedder();
        services.Runtime.Add(new FakeModel("fake-colpali") { Kind = ModelKinds.MultiVectorEmbedding, Clients = { [typeof(IMultiVectorEmbedder)] = colpali } });
        string folder = Path.Combine(services.Directory, "docs");
        Directory.CreateDirectory(folder);
        // A deck written by python-pptx (two title-and-content slides): LibreOffice wants a slide master and layouts, which DocumentFixtures.Pptx leaves out.
        File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", "slides.pptx"), Path.Combine(folder, "deck.pptx"));
        DocumentFixtures.Docx(Path.Combine(folder, "memo.docx"), "Harbour schedule", "The ship leaves at noon.");
        var page = new SearchPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.SetFolder(folder);
        await RunAsync(page, page.IndexCommand);
        Assert.Equal(3, colpali.Images);

        string store = SearchIndexStore.PathFor(services.Services.Pages.DirectoryFor("search"), folder);
        var stored = SearchIndexStore.Load(store)!;
        Assert.All(stored.Chunks, chunk => Assert.True(chunk.IsPageImage));
        var slides = stored.Chunks.Where(chunk => chunk.File.EndsWith("deck.pptx", StringComparison.Ordinal)).ToList();
        Assert.Equal([1, 2], slides.Select(chunk => chunk.Page));
        Assert.Contains("Volcano eruptions", slides[0].Text, StringComparison.Ordinal);
        Assert.Contains("Tax returns", slides[1].Text, StringComparison.Ordinal);
        var memo = Assert.Single(stored.Chunks, chunk => chunk.File.EndsWith("memo.docx", StringComparison.Ordinal));
        Assert.Contains("ship leaves", memo.Text, StringComparison.Ordinal);

        // The slide's text is found by keyword; the hit is a slide image with a thumbnail rendered from the cached conversion.
        page.Panel.Apply(new Dictionary<string, string> { ["mode"] = SearchMode.Keyword });
        page.Query = "volcano";
        await RunAsync(page, page.SearchCommand);
        var hit = Assert.Single(page.Results);
        Assert.True(hit.Hit.PageImage);
        Assert.Equal("slide 1", hit.Location);
        await hit.LoadThumbnailAsync(action => action());
        Assert.NotNull(hit.Thumbnail);
        Assert.True(File.Exists(OfficePageConverter.CachePath(Path.Combine(folder, "deck.pptx"))));

        // Unchanged files are kept; a changed one is converted again.
        await RunAsync(page, page.IndexCommand);
        Assert.Equal(3, colpali.Images);
        string memoPath = Path.Combine(folder, "memo.docx");
        DocumentFixtures.Docx(memoPath, "Glacier retreat", "The ice moved back.");
        File.SetLastWriteTimeUtc(memoPath, DateTime.UtcNow.AddMinutes(1));
        await RunAsync(page, page.IndexCommand);
        Assert.Equal(4, colpali.Images);
        Assert.Contains("ice moved back", SearchIndexStore.Load(store)!.Chunks.Single(chunk => chunk.File == memoPath).Text, StringComparison.Ordinal);

        // A deck LibreOffice cannot convert (no slide master; LibreOffice 26.2 refuses it) keeps its text, and the failure is remembered.
        string plain = Path.Combine(folder, "plain.pptx");
        DocumentFixtures.Pptx(plain, "Coral reefs");
        await RunAsync(page, page.IndexCommand);
        var plainChunks = SearchIndexStore.Load(store)!.Chunks.Where(chunk => chunk.File == plain).ToList();
        Assert.NotEmpty(plainChunks);
        if (!plainChunks.Any(chunk => chunk.IsPageImage))
        {
            Assert.Equal(4, colpali.Images);
            Assert.Contains("Coral reefs", plainChunks[0].Text, StringComparison.Ordinal);
            Assert.True(File.Exists(Path.ChangeExtension(OfficePageConverter.CachePath(plain), ".failed")));
            await Assert.ThrowsAsync<InvalidDataException>(() => OfficePageConverter.ConvertAsync(plain, TestContext.Current.CancellationToken));
        }
    }

    [Fact]
    public void OfficePageConverter_KeepsItsProfileInTheCacheFolder_AndDeletesThoseOfEndedProcesses()
    {
        using var services = new TestServices();
        // The default follows the storage layout (#2343), not the temp folder.
        Assert.EndsWith(Path.Combine("studio", "pages"), OfficePageConverter.CacheDirectory, StringComparison.Ordinal);
        string cache = Path.Combine(services.Directory, "pages");
        using (new PageCache(cache))
        {
            string ended = Path.Combine(cache, "libreoffice-profile-999999999");
            string other = Path.Combine(cache, "libreoffice-profile-notes");
            Directory.CreateDirectory(Path.Combine(ended, "user"));
            Directory.CreateDirectory(other);

            string profile = OfficePageConverter.Profile();
            Assert.Equal(Path.Combine(cache, "libreoffice-profile-" + Environment.ProcessId.ToString(CultureInfo.InvariantCulture)), profile);
            Assert.Contains("DisableMacrosExecution", File.ReadAllText(Path.Combine(profile, "user", "registrymodifications.xcu")), StringComparison.Ordinal);
            Assert.False(Directory.Exists(ended));
            Assert.True(Directory.Exists(other));
            Assert.Equal(profile, OfficePageConverter.Profile());
        }
    }

    // Points the converter's cache at a folder of the test, and back afterwards.
    private sealed class PageCache : IDisposable
    {
        private readonly string _before = OfficePageConverter.CacheDirectory;

        public PageCache(string directory) => OfficePageConverter.CacheDirectory = directory;

        public void Dispose() => OfficePageConverter.CacheDirectory = _before;
    }

    [Fact]
    public void OfficePageConverter_ConvertsDocumentsAndPresentations_NotSpreadsheets()
    {
        Assert.True(OfficePageConverter.IsConvertible("a/b.PPTX"));
        Assert.True(OfficePageConverter.IsConvertible("b.odt"));
        Assert.True(OfficePageConverter.IsConvertible("b.doc"));
        Assert.False(OfficePageConverter.IsConvertible("b.xlsx"));
        Assert.False(OfficePageConverter.IsConvertible("b.pdf"));
        Assert.True(OfficePageConverter.IsPresentation("b.odp"));
        Assert.False(OfficePageConverter.IsPresentation("b.docx"));
        Assert.Null(OfficePageConverter.Locate(OfficePageConverter.Disabled));
        Assert.Null(OfficePageConverter.Locate(Path.Combine(Path.GetTempPath(), "no-such-soffice")));
        Assert.Equal("slide 2", LocationLabel.For("deck.odp", 2, 0, ""));
    }

    [Fact]
    public void Pieces_InvertedIndex_AndMerges()
    {
        string text = string.Join(' ', Enumerable.Range(0, 50).Select(i => $"w{i}"));
        var pieces = LongTextSplitter.Split(text, piece => piece.Split(' ').Length + 2, 12);
        Assert.All(pieces, piece => Assert.True(piece.Split(' ').Length + 2 < 12, piece));
        Assert.Equal(text.Split(' '), pieces.SelectMany(piece => piece.Split(' ')));
        Assert.Equal(["short"], LongTextSplitter.Split("short", _ => 3, 12));
        Assert.Equal(4, LongTextSplitter.Split(text, _ => 100, 12, maxPieces: 4).Count);

        var index = new SparseInvertedIndex([new SparseVector([1, 5], [1, 2]), null, new SparseVector([5], [3]), new SparseVector([7], [1])]);
        Assert.Equal([(2, 3f), (0, 2f)], index.Search(new SparseVector([5, 9], [1, 1]), 10));

        var merged = SparseSearchEncoder.Max([new SparseVector([1, 5], [1, 2]), new SparseVector([3, 5], [4, 1])]);
        Assert.Equal([1, 3, 5], merged.Indices.ToArray());
        Assert.Equal([1f, 4f, 2f], merged.Values.ToArray());

        var joined = LateInteractionSearchEncoder.Join([new MultiVectorEmbedding(new float[] { 1, 0 }, 2), new MultiVectorEmbedding(new float[] { 0, 1, 1, 0 }, 2)], 2);
        Assert.Equal(3, joined.Count);
    }

    [Theory]
    [InlineData("""{"model_type":"bert","architectures":["HF_ColBERT"]}""", null, null, ModelKinds.MultiVectorEmbedding)]
    [InlineData("""{"model_type":"colpali","architectures":["ColPaliForRetrieval"]}""", null, null, ModelKinds.MultiVectorEmbedding)]
    [InlineData("""{"model_type":"colqwen2","architectures":["ColQwen2ForRetrieval"]}""", null, null, ModelKinds.MultiVectorEmbedding)]
    [InlineData("""{"model_type":"colmodernvbert","architectures":["ColModernVBertForRetrieval"]}""", null, null, ModelKinds.MultiVectorEmbedding)]
    [InlineData("""{"model_type":"modernvbert"}""", """[{"idx":0,"type":"sentence_transformers.base.modules.transformer.Transformer"},{"idx":1,"type":"sentence_transformers.base.modules.dense.Dense"}]""", """{"model_type":"MultiVectorEncoder","similarity_fn_name":null}""", ModelKinds.MultiVectorEmbedding)]
    [InlineData("""{"model_type":"modernbert","architectures":["ModernBertModel"]}""", """[{"idx":0,"type":"sentence_transformers.models.Transformer"},{"idx":1,"type":"pylate.models.Dense.Dense"}]""", """{"similarity_fn_name":"MaxSim"}""", ModelKinds.MultiVectorEmbedding)]
    [InlineData("""{"model_type":"bert","architectures":["BertForMaskedLM"]}""", """[{"idx":0,"type":"sentence_transformers.sparse_encoder.models.MLMTransformer"},{"idx":1,"type":"sentence_transformers.sparse_encoder.models.SpladePooling"}]""", """{"similarity_fn_name":"dot"}""", ModelKinds.SparseEmbedding)]
    [InlineData("""{"model_type":"bert","architectures":["BertModel"]}""", """[{"idx":0,"type":"sentence_transformers.models.Transformer"},{"idx":1,"type":"sentence_transformers.models.Pooling"}]""", """{"similarity_fn_name":"cosine"}""", ModelKindCatalog.Embeddings)]
    public void CheckpointFolders_OfColbertAndSplade_GetTheirKinds(string config, string? modules, string? sentenceTransformers, string kind)
    {
        using var services = new TestServices();
        string folder = Path.Combine(services.Directory, "model");
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.json"), config);
        if (modules is not null)
        {
            File.WriteAllText(Path.Combine(folder, "modules.json"), modules);
        }

        if (sentenceTransformers is not null)
        {
            File.WriteAllText(Path.Combine(folder, "config_sentence_transformers.json"), sentenceTransformers);
        }

        Assert.Equal(kind, ModelInspector.Inspect(folder).Kind);
        Assert.True(ModelKindCatalog.For(kind).Runnable);
    }

    [Theory]
    [InlineData("colbertv2.0", ModelKinds.MultiVectorEmbedding)]
    [InlineData("answerai-colbert-small-v1", ModelKinds.MultiVectorEmbedding)]
    [InlineData("GTE-ModernColBERT-v1", ModelKinds.MultiVectorEmbedding)]
    [InlineData("splade-cocondenser-ensembledistil", ModelKinds.SparseEmbedding)]
    [InlineData("Splade_PP_en_v1", ModelKinds.SparseEmbedding)]
    public void TheReleasedFolders_GetTheirKinds(string folder, string kind)
        => Assert.Equal(kind, ModelInspector.Inspect(RealStudioSession.Require("hf/" + folder)).Kind);

    [Fact]
    public void Packages_AreSortedByTheirMetadataAndGraphs()
    {
        Assert.Equal(ModelKinds.MultiVectorEmbedding, ModelInspector.KindOf(ModelKinds.TextGeneration, new HashSet<string> { "embed" }, "colbertv2.0", null, lateInteraction: true));
        Assert.Equal(ModelKinds.SparseEmbedding, ModelInspector.KindOf(ModelKinds.TextGeneration, new HashSet<string> { "sparse_embed" }, "splade", null));
        Assert.Equal(ModelKindCatalog.Embeddings, ModelInspector.KindOf(ModelKinds.TextGeneration, new HashSet<string> { "embed" }, "minilm", null));
        Assert.Equal(ModelKinds.TextGeneration, ModelInspector.KindOf(ModelKinds.TextGeneration, new HashSet<string> { "decode", "embed" }, "qwen3", null, lateInteraction: true));
    }
}
