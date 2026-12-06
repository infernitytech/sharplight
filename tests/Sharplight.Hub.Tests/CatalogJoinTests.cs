using Sharplight.CatalogTool;
using Sharplight.Hub.Catalog;
using Sharplight.Models;
using Sharplight.Package;

namespace Sharplight.Hub.Tests;

/// <summary>
/// Catalog file sets with <see cref="CatalogFileSet.Join"/> (#1891): a checkpoint published as byte ranges of one file
/// (<c>evo2_40b.pt.part0</c> + <c>.part1</c>) is joined after the checksummed download, on a small synthetic split.
/// </summary>
public sealed class CatalogJoinTests : IDisposable
{
    private const string Repository = "owner/Split";

    private readonly FakeHub _hub = new();
    private readonly TempDirectory _directory = new();
    private readonly HttpClient _http;
    private readonly ModelStore _store;
    private readonly List<string> _conversions = [];
    private readonly byte[] _part0 = FakeRepository.Content("part0", 5_000);
    private readonly byte[] _part1 = FakeRepository.Content("part1", 3_000);
    private readonly byte[] _part2 = FakeRepository.Content("part2", 1_500);

    public CatalogJoinTests()
    {
        _hub.Add(Repository).With("config.json", "{}").With("model.pt.part0", _part0).With("model.pt.part1", _part1).With("model.pt.part2", _part2)
            .With("README.md", "readme");
        _http = _hub.CreateClient();
        _store = new ModelStore(_directory.Path);
    }

    private byte[] Joined => [.. _part0, .. _part1, .. _part2];

    public void Dispose()
    {
        _http.Dispose();
        _hub.Dispose();
        _directory.Dispose();
    }

    [Fact]
    public async Task InstallJoinsThePartsBeforeConverting()
    {
        var plan = await PlanAsync();

        var result = await CreatePuller().PullAsync(plan, new PullOptions { KeepSource = true }, TestContext.Current.CancellationToken);

        var folder = Assert.Single(_conversions);
        Assert.Equal(Joined, File.ReadAllBytes(Path.Combine(folder, "model.pt")));
        Assert.Equal(["config.json", "model.pt"], Directory.GetFiles(folder).Select(Path.GetFileName).Order(StringComparer.Ordinal));
        Assert.Equal(2 + Joined.Length, result.DownloadedBytes);
        Assert.Contains(result.Manifest.SourceFiles, file => file.Path.EndsWith("model.pt.part1", StringComparison.Ordinal));
    }

    [Fact]
    public async Task InstallOfAVariantThatNeedsANewerHostFailsBeforeDownloading()
    {
        var plan = await PlanAsync();
        var variant = plan.Variant with { Requires = [CatalogHostFeatures.Join, "future-feature"] };
        var future = CatalogInstallPlan.For(plan.Entry with { Variants = [variant] }, variant);

        Assert.Equal(["future-feature"], future.MissingFeatures);
        var error = await Assert.ThrowsAsync<HubException>(() => CreatePuller().PullAsync(future, null, TestContext.Current.CancellationToken));
        Assert.Contains("newer version", error.Message, StringComparison.Ordinal);
        Assert.Empty(_hub.Requests);
        Assert.Empty(_conversions);
    }

    [Fact]
    public async Task ReinstallOfAJoinedSourceDoesNotDownloadThePartsAgain()
    {
        var plan = await PlanAsync();
        var puller = CreatePuller();
        await puller.PullAsync(plan, new PullOptions { KeepSource = true }, TestContext.Current.CancellationToken);
        _hub.Requests.Clear();

        var again = await puller.PullAsync(plan, new PullOptions { KeepSource = true, Force = true }, TestContext.Current.CancellationToken);

        Assert.False(again.UpToDate);
        Assert.Equal(0, _hub.CountRequests("model.pt.part0") + _hub.CountRequests("model.pt.part1") + _hub.CountRequests("model.pt.part2"));
        Assert.Equal(Joined, File.ReadAllBytes(Path.Combine(_conversions[^1], "model.pt")));
    }

    [Fact]
    public async Task InterruptedAppendIsCutBackAndJoinedAgain()
    {
        var folder = Path.Combine(_directory.Path, "join");
        Directory.CreateDirectory(folder);
        var join = Join(folder);
        File.WriteAllBytes(join.Parts[0].Path, [.. _part0, .. _part1.AsSpan(0, 1_000)]);
        File.WriteAllBytes(join.Parts[1].Path, _part1);
        File.WriteAllBytes(join.Parts[2].Path, _part2);
        File.WriteAllBytes(join.Into, [1, 2, 3]);

        join.Resume();

        Assert.False(File.Exists(join.Into));
        Assert.Equal(_part0.Length, new FileInfo(join.Parts[0].Path).Length);
        Assert.Equal(_part1.Length + _part2.Length, join.ExtraBytes);
        await join.RunAsync(TestContext.Current.CancellationToken);
        Assert.Equal(Joined, File.ReadAllBytes(join.Into));
        Assert.All(join.Parts, part => Assert.False(File.Exists(part.Path)));
        Assert.True(join.IsDone);
        Assert.Equal(0, join.ExtraBytes);
    }

    [Fact]
    public async Task InterruptionAfterTheRenameOnlyDeletesTheLeftoverParts()
    {
        var folder = Path.Combine(_directory.Path, "join");
        Directory.CreateDirectory(folder);
        var join = Join(folder);
        File.WriteAllBytes(join.Into, Joined);
        File.WriteAllBytes(join.Parts[2].Path, _part2);

        join.Resume();
        await join.RunAsync(TestContext.Current.CancellationToken);

        Assert.Equal(Joined, File.ReadAllBytes(join.Into));
        Assert.False(File.Exists(join.Parts[2].Path));
    }

    [Fact]
    public void ValidatorChecksTheJoins()
    {
        var variant = CatalogSamples.Variant() with
        {
            Files = [CatalogSamples.File("Model-Q8_0.gguf"), CatalogSamples.File("model.pt.part0"), CatalogSamples.File("model.pt.part1")],
            Requires = [CatalogHostFeatures.Join],
        };
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("ok", variant with { Join = [new() { Into = "model.pt", Parts = ["model.pt.part0", "model.pt.part1"] }] }))));

        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("one", variant with { Join = [new() { Into = "model.pt", Parts = ["model.pt.part0"] }] }))),
            problem => problem.Contains("at least two parts", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("unknown", variant with { Join = [new() { Into = "model.pt", Parts = ["model.pt.part0", "model.pt.part9"] }] }))),
            problem => problem.Contains("'model.pt.part9' is not a listed file", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("listed", variant with { Join = [new() { Into = "Model-Q8_0.gguf", Parts = ["model.pt.part0", "model.pt.part1"] }] }))),
            problem => problem.Contains("join target 'Model-Q8_0.gguf'", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("primary", variant with { Primary = "model.pt.part0", Join = [new() { Into = "model.pt", Parts = ["model.pt.part0", "model.pt.part1"] }] }))),
            problem => problem.Contains("is a part that is joined", StringComparison.Ordinal));
    }

    [Fact]
    public void MemoryEstimateCountsThePartsByTheJoinedName()
    {
        var variant = CatalogSamples.Variant() with
        {
            Primary = "",
            Files = [CatalogSamples.File("config.json", 10), CatalogSamples.File("model.pt.part0", 4_000_000), CatalogSamples.File("model.pt.part1", 4_000_000)],
        };
        var entry = CatalogSamples.Entry("split", variant);

        Assert.Equal(0, MemoryEstimate.For(entry, variant));
        Assert.True(MemoryEstimate.For(entry, variant with { Join = [new() { Into = "model.pt", Parts = ["model.pt.part0", "model.pt.part1"] }] }) > 8_000_000);
    }

    private PlannedJoin Join(string folder) => new(Path.Combine(folder, "model.pt"),
        [(Path.Combine(folder, "model.pt.part0"), _part0.Length), (Path.Combine(folder, "model.pt.part1"), _part1.Length), (Path.Combine(folder, "model.pt.part2"), _part2.Length)]);

    /// <summary>A variant of the split repository with a join, resolved against the fake Hub (the resolver keeps the join).</summary>
    private async Task<CatalogInstallPlan> PlanAsync()
    {
        var variant = new CatalogVariant
        {
            Id = "bf16-pytorch", Label = "BF16 PyTorch", Format = ModelFormats.PyTorch, Quantization = "BF16", Repository = Repository,
            Include = ["config.json", "model.pt.part*"],
            Requires = [CatalogHostFeatures.Join],
            Join = [new CatalogFileJoin { Into = "model.pt", Parts = ["model.pt.part0", "model.pt.part1", "model.pt.part2"] }],
        };
        var catalog = CatalogSamples.Catalog(CatalogSamples.Entry("split", variant));
        var resolved = await new CatalogResolver(new HubClient(_http, _hub.Options()), _ => { }).ResolveAsync(catalog, ResolveMode.Missing, null, TestContext.Current.CancellationToken);
        Assert.Empty(CatalogValidator.Validate(resolved));
        var entry = resolved.Entries[0];
        Assert.Equal(3, entry.Variants[0].Join![0].Parts.Count);
        Assert.Equal(4, entry.Variants[0].Files.Count);
        _hub.Requests.Clear();
        return CatalogInstallPlan.For(entry, entry.Variants[0]);
    }

    private ModelPuller CreatePuller()
    {
        var options = _hub.Options();
        return new ModelPuller(new HubClient(_http, options), new FileDownloader(_http, options), _store, TestHost.Packages)
        {
            FreeSpace = _ => 1L << 40,
            CompositeConverter = FakeConvert,
        };
    }

    private ConversionResult FakeConvert(string primary, IReadOnlyList<KeyValuePair<string, string>> auxiliary, string destination, Action<string>? log)
    {
        Assert.True(Directory.Exists(primary));
        _conversions.Add(primary);
        File.WriteAllText(destination, "package");
        return new ConversionResult(destination, "Model", "decoder", "pytorch", 1, 1, 7, TimeSpan.Zero, TimeSpan.Zero, 0, 0, "striped_hyena");
    }
}
