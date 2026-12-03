using Sharplight.CatalogTool;
using Sharplight.Hub.Catalog;
using Sharplight.Package;

namespace Sharplight.Hub.Tests;

/// <summary>
/// Installs a tiny entry of the committed catalog from the real Hub, end to end (pinned download, checksum, conversion, registration);
/// runs only when <c>SHARPLIGHT_HUB_NETWORK_TESTS=1</c> (downloads about 31 MB).
/// </summary>
public sealed class RealCatalogInstallTests
{
    private const string EnableVariable = "SHARPLIGHT_HUB_NETWORK_TESTS";

    [Fact]
    public async Task InstallsTheSmallestWhisperFromTheCatalog()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable(EnableVariable) == "1", $"set {EnableVariable}=1 to run network tests");
        var root = CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory);
        var catalog = VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(root, CatalogPaths.Catalog)));
        var entry = catalog.Find("whisper-tiny")!;
        var plan = CatalogInstallPlan.For(entry, entry.Variants.Single(variant => variant.Id == "q5-1-whispercpp"));
        using var directory = new TempDirectory();
        using var http = HubClientOptions.CreateHttpClient();
        var options = HubClientOptions.FromEnvironment();
        var puller = new ModelPuller(new HubClient(http, options), new FileDownloader(http, options), new ModelStore(directory.Path), TestHost.Packages);

        var result = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);
        var again = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal("whisper-tiny/q5-1-whispercpp", result.Manifest.Catalog);
        Assert.Equal(plan.Variant.Revision, result.Manifest.Commit);
        Assert.NotEmpty(ModelPackage.Inspect(result.Manifest.PackagePath).Definition.Graphs);
        Assert.True(again.UpToDate);
    }

    /// <summary>
    /// The audio entries of #17 (CLAP, MusicGen small and medium, htdemucs; about 11 GB): pinned download, conversion of pickled
    /// <c>pytorch_model.bin</c> files (CLAP, MusicGen medium), a composite T5 + decoder + codec checkpoint (MusicGen) and a third-party
    /// conversion (Demucs) and the demucs package's own Hub layout (htdemucs_ft bag, htdemucs_6s; #863).
    /// </summary>
    /// <param name="entryId">The catalog entry.</param>
    /// <param name="architecture">The architecture of the converted package.</param>
    [Theory]
    [InlineData("clap-htsat-unfused", "clap")]
    [InlineData("musicgen-small", "musicgen")]
    [InlineData("musicgen-medium", "musicgen")]
    [InlineData("htdemucs", "demucs")]
    [InlineData("htdemucs-ft", "demucs")]
    [InlineData("htdemucs-6s", "demucs")]
    public async Task InstallsTheAudioEntriesFromTheCatalog(string entryId, string architecture)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable(EnableVariable) == "1", $"set {EnableVariable}=1 to run network tests");
        var root = CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory);
        var catalog = VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(root, CatalogPaths.Catalog)));
        var entry = catalog.Find(entryId)!;
        var plan = CatalogInstallPlan.For(entry, entry.Variants.Single(variant => variant.Recommended));
        using var directory = new TempDirectory();
        using var http = HubClientOptions.CreateHttpClient();
        var options = HubClientOptions.FromEnvironment();
        var puller = new ModelPuller(new HubClient(http, options), new FileDownloader(http, options), new ModelStore(directory.Path), TestHost.Packages);

        var result = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(plan.Variant.Revision, result.Manifest.Commit);
        var definition = ModelPackage.Inspect(result.Manifest.PackagePath).Definition;
        Assert.Equal(architecture, definition.Architecture);
        Assert.NotEmpty(definition.Graphs);
    }

    /// <summary>
    /// GLiNER small (#833; about 613 MB): the release has no tokenizer, so its entry installs microsoft/deberta-v3-small's config.json and
    /// spm.model beside the model folder (<c>besideVariantFolder</c>), where the importer finds the backbone; the package has the
    /// <c>extract_entities</c> graph. Without the companion (and no copy in the Hugging Face cache) the conversion fails.
    /// </summary>
    [Fact]
    public async Task InstallsGlinerWithItsBackboneTokenizerBesideIt()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable(EnableVariable) == "1", $"set {EnableVariable}=1 to run network tests");
        var root = CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory);
        var catalog = VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(root, CatalogPaths.Catalog)));
        var entry = catalog.Find("gliner-small-v2.1")!;
        var plan = CatalogInstallPlan.For(entry, entry.Variants.Single(variant => variant.Recommended));
        using var directory = new TempDirectory();
        using var http = HubClientOptions.CreateHttpClient();
        var options = HubClientOptions.FromEnvironment();
        var puller = new ModelPuller(new HubClient(http, options), new FileDownloader(http, options), new ModelStore(directory.Path), TestHost.Packages);

        var result = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(plan.Variant.Revision, result.Manifest.Commit);
        Assert.Contains(result.Manifest.SourceFiles, file => file.Path == "deberta-v3-small/spm.model");
        var definition = ModelPackage.Inspect(result.Manifest.PackagePath).Definition;
        Assert.Contains(definition.Graphs, graph => graph.Name == Sharplight.Models.WellKnown.ExtractEntitiesGraph);
    }

    /// <summary>
    /// GLiNER bi small (#1018; about 700 MB): the release has its own tokenizer.json and the label encoder's weights, but not the label encoder's
    /// tokenizer, so its entry installs sentence-transformers/all-MiniLM-L6-v2's config and tokenizer beside the model folder, named like that
    /// repository (where the importer looks for the <c>labels_encoder</c>); the package has both entity extraction graphs.
    /// </summary>
    [Fact]
    public async Task InstallsGlinerBiEncoderWithItsLabelTokenizerBesideIt()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable(EnableVariable) == "1", $"set {EnableVariable}=1 to run network tests");
        var root = CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory);
        var catalog = VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(root, CatalogPaths.Catalog)));
        var entry = catalog.Find("gliner-bi-small-v1.0")!;
        var plan = CatalogInstallPlan.For(entry, entry.Variants.Single(variant => variant.Recommended));
        using var directory = new TempDirectory();
        using var http = HubClientOptions.CreateHttpClient();
        var options = HubClientOptions.FromEnvironment();
        var puller = new ModelPuller(new HubClient(http, options), new FileDownloader(http, options), new ModelStore(directory.Path), TestHost.Packages);

        var result = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(plan.Variant.Revision, result.Manifest.Commit);
        Assert.Contains(result.Manifest.SourceFiles, file => file.Path == "all-MiniLM-L6-v2/tokenizer.json");
        var definition = ModelPackage.Inspect(result.Manifest.PackagePath).Definition;
        Assert.Contains(definition.Graphs, graph => graph.Name == Sharplight.Models.WellKnown.ExtractEntitiesGraph);
        Assert.Contains(definition.Graphs, graph => graph.Name == Sharplight.Models.WellKnown.EncodeEntityTypesGraph);
    }
}
