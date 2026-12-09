using Sharplight.ModelFeed.Publishing;
using Sharplight.ModelFeed.Resolution;
using Sharplight.ModelFeed.Sets;
using Sharplight.ModelFeed.Versioning;

namespace Sharplight.ModelFeed.Tests;

public sealed class ModelSetTests
{
    private const long GiB = 1L << 30;

    private static Func<PackageManifest, PackageManifest> Variant(string group, string variant, long gpuBytes, long cpuBytes, bool recommended = false, string engine = ">=0.1.0") =>
        manifest => manifest with
        {
            Group = new PackageGroup { Id = group, Name = "Model " + group, Variant = variant, Recommended = recommended, Size = manifest.PrimaryFile!.Size },
            Requirements = manifest.Requirements! with
            {
                Engine = engine,
                Memory =
                [
                    new MemoryRequirement { Device = "gpu", Weights = gpuBytes, Overhead = 100, PerSlotContext = new SlotContextMemory { Tokens = 4096, Bytes = 10 } },
                    new MemoryRequirement { Device = "cpu", Weights = cpuBytes, Overhead = 0 },
                ],
            },
        };

    private static FeedModelSet Set(string id, string device, params FeedSetComponent[] components) =>
        new() { Id = id, Purpose = FeedSetPurposes.Rag, Device = device, Name = id, Components = components };

    private static FeedSetComponent Component(string role, string model, string? variant = null, bool optional = false) =>
        new() { Role = role, Model = model, Variant = variant, Optional = optional };

    private static async Task<TestFeed> FeedAsync()
    {
        var feed = new TestFeed();
        await feed.PublishAsync(
            await feed.StageAsync("embed.f32", "1.0.0", size: 1000, customize: Variant("embed", "f32", 1000, 2000, recommended: true)),
            await feed.StageAsync("embed.f16", "1.0.0", size: 500, customize: Variant("embed", "f16", 500, 1000)),
            await feed.StageAsync("rerank.f32", "1.0.0", size: 700, customize: Variant("rerank", "f32", 700, 1400, recommended: true)),
            await feed.StageAsync("chat.q4", "1.0.0", size: 3000, customize: Variant("chat", "q4", 3000, 6000, recommended: true)));
        return feed;
    }

    private static readonly FeedModelSet[] Definitions =
    [
        Set("rag-gpu", FeedSetDevices.Gpu,
            Component(FeedSetRoles.Embedding, "embed"),
            Component(FeedSetRoles.Reranker, "rerank", "f32"),
            Component(FeedSetRoles.Captioner, "chat", "q4"),
            Component(FeedSetRoles.Generation, "chat", "q4", optional: true),
            Component(FeedSetRoles.SpeechRecognition, "whisper", optional: true)),
        Set("rag-missing", FeedSetDevices.Gpu, Component(FeedSetRoles.Embedding, "embed"), Component(FeedSetRoles.Reranker, "nothing")),
        Set("rag-cpu", FeedSetDevices.Cpu, Component(FeedSetRoles.Embedding, "embed", "f16"), Component(FeedSetRoles.Generation, "chat", optional: true)),
    ];

    [Fact]
    public async Task Publish_ResolvesTheSetsAgainstTheChannel_AndChainsThemIntoTheSignedIndex()
    {
        using var feed = await FeedAsync();
        var problems = new List<string>();
        await feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, new FeedPublishOptions { Sets = Definitions, SetProblem = problems.Add }, TestContext.Current.CancellationToken);

        var client = feed.Client();
        var snapshot = await client.GetSnapshotAsync(TestContext.Current.CancellationToken);
        Assert.Equal("catalog/sets.json", snapshot.Index.Resources.Sets);
        Assert.Equal(2, snapshot.Index.Catalog.Sets);
        Assert.NotNull(snapshot.Index.Catalog.SetsDigest);
        var listing = await client.GetSetListingAsync(snapshot, TestContext.Current.CancellationToken);
        Assert.Equal(["rag-gpu", "rag-cpu"], listing.Sets.Select(set => set.Id));

        var gpu = listing.Sets[0];
        Assert.Equal(["embed.f32", "rerank.f32", "chat.q4", "chat.q4"], gpu.Components.Select(component => component.Package));
        Assert.Null(gpu.Components[0].Variant);
        Assert.Equal("1.0.0", gpu.Components[0].Version);
        Assert.Equal("Model embed", gpu.Components[0].Name);
        Assert.Equal(1000 + 100 + 10, gpu.Components[0].Memory);
        Assert.Equal(">=0.1.0", gpu.Components[0].Requirements!.Engine);
        Assert.Empty(gpu.Components[0].Requirements!.Memory);
        // The package filling two roles counts once; the optional generation role is the same package.
        Assert.Equal(1110 + 810 + 3110, gpu.RequiredMemory);
        Assert.Equal(gpu.RequiredMemory, gpu.Memory);
        Assert.Equal(3110, gpu.LargestComponentMemory);
        Assert.Equal(1000 + 700 + 3000, gpu.RequiredDownload);

        var cpu = listing.Sets[1];
        Assert.Equal(1000, cpu.RequiredMemory);
        Assert.Equal(1000 + 6000, cpu.Memory);
        Assert.Equal(500 + 3000, cpu.Download);

        Assert.Contains(problems, problem => problem.Contains("rag-missing", StringComparison.Ordinal) && problem.Contains("not listed", StringComparison.Ordinal));
        Assert.Contains(problems, problem => problem.Contains("whisper", StringComparison.Ordinal) && problem.Contains("optional", StringComparison.Ordinal));
        Assert.Empty(await FeedVerifier.VerifyAsync(feed.Client(), packageFiles: false, cancellationToken: TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task SetListing_IsVerifiedAgainstItsDigest()
    {
        using var feed = await FeedAsync();
        await feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, new FeedPublishOptions { Sets = Definitions }, TestContext.Current.CancellationToken);
        var client = feed.Client();
        var snapshot = await client.GetSnapshotAsync(TestContext.Current.CancellationToken);
        var path = feed.PathOf("catalog/sets.json");
        await File.WriteAllTextAsync(path, (await File.ReadAllTextAsync(path, TestContext.Current.CancellationToken)).Replace("rag-cpu", "rag-cpx", StringComparison.Ordinal), TestContext.Current.CancellationToken);
        await Assert.ThrowsAsync<FeedVerificationException>(() => client.GetSetListingAsync(snapshot, TestContext.Current.CancellationToken));
        Assert.Contains(await FeedVerifier.VerifyAsync(feed.Client(), packageFiles: false, cancellationToken: TestContext.Current.CancellationToken), problem => problem.StartsWith("sets:", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Publishing_WithoutDefinitions_KeepsTheChannelsSets_AtTheNewVersions()
    {
        using var feed = await FeedAsync();
        await feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, new FeedPublishOptions { Sets = Definitions }, TestContext.Current.CancellationToken);
        await feed.PublishAsync(await feed.StageAsync("embed.f32", "1.1.0", size: 1200, customize: Variant("embed", "f32", 1200, 2400, recommended: true)));

        var client = feed.Client();
        var listing = await client.GetSetListingAsync(await client.GetSnapshotAsync(TestContext.Current.CancellationToken), TestContext.Current.CancellationToken);
        Assert.Equal(["rag-gpu", "rag-cpu"], listing.Sets.Select(set => set.Id));
        Assert.Equal("1.1.0", listing.Sets[0].Components[0].Version);
        Assert.Equal(1200, listing.Sets[0].Components[0].Size);

        await feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, new FeedPublishOptions { Sets = [] }, TestContext.Current.CancellationToken);
        Assert.Empty((await client.GetSetListingAsync(await client.GetSnapshotAsync(TestContext.Current.CancellationToken), TestContext.Current.CancellationToken)).Sets);
    }

    [Fact]
    public void Resolve_RejectsInvalidDefinitions()
    {
        Assert.Throws<FeedFormatException>(() => FeedSetListing.Resolve([Set("Bad Id", FeedSetDevices.Gpu, Component(FeedSetRoles.Embedding, "embed"))], []));
        Assert.Throws<FeedFormatException>(() => FeedSetListing.Resolve([Set("a", "npu", Component(FeedSetRoles.Embedding, "embed"))], []));
        Assert.Throws<FeedFormatException>(() => FeedSetListing.Resolve([Set("a", FeedSetDevices.Gpu, Component(FeedSetRoles.Embedding, "embed", optional: true))], []));
        Assert.Throws<FeedFormatException>(() => FeedSetListing.Resolve(
            [Set("a", FeedSetDevices.Gpu, Component(FeedSetRoles.Embedding, "embed")), Set("a", FeedSetDevices.Cpu, Component(FeedSetRoles.Embedding, "embed"))], []));
    }

    [Fact]
    public async Task Selector_TakesTheFirstSetThatFits()
    {
        using var feed = await FeedAsync();
        await feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, new FeedPublishOptions { Sets = Definitions }, TestContext.Current.CancellationToken);
        var client = feed.Client();
        var listing = await client.GetSetListingAsync(await client.GetSnapshotAsync(TestContext.Current.CancellationToken), TestContext.Current.CancellationToken);

        var bigGpu = new SetHardware { GpuMemoryBytes = 10_000, LargestGpuMemoryBytes = 10_000, SystemMemoryBytes = 100_000 };
        var choice = FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, bigGpu);
        Assert.Equal("rag-gpu", choice!.Set.Id);
        Assert.True(choice.OptionalFits);
        Assert.Equal(4700, choice.Download);

        // Enough GPU memory in total, but the largest model does not fit one GPU: the CPU set.
        var twoSmallGpus = new SetHardware { GpuMemoryBytes = 6000, LargestGpuMemoryBytes = 3000, SystemMemoryBytes = 100_000 };
        var fits = FeedSetSelector.Evaluate(listing, FeedSetPurposes.Rag, twoSmallGpus);
        Assert.False(fits[0].Fits);
        Assert.Contains(fits[0].Reasons, reason => reason.Contains("one GPU", StringComparison.Ordinal));
        Assert.Equal("rag-cpu", FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, twoSmallGpus)!.Set.Id);

        var noGpu = new SetHardware { SystemMemoryBytes = 5000 };
        var cpu = FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, noGpu)!;
        Assert.Equal("rag-cpu", cpu.Set.Id);
        Assert.False(cpu.OptionalFits);

        Assert.Null(FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, new SetHardware { SystemMemoryBytes = 500 }));
        Assert.Null(FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, bigGpu with { SystemMemoryBytes = 100_000, FreeDiskBytes = 100 }));
        Assert.Empty(FeedSetSelector.Evaluate(listing, "translation", bigGpu));

        // Installed packages need no download.
        var installed = FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, bigGpu with { Installed = new HashSet<string>(["chat.q4"], StringComparer.Ordinal), FreeDiskBytes = 2000 });
        Assert.Equal(1700, installed!.Download);
    }

    [Fact]
    public void Selector_OffersTheLargeRagSetFrom48GbOfGpuMemory_WithItsPublishedFigures()
    {
        // rag-gpu-large as stable/catalog/sets.json listed it on 2026-12-09 (#2745): 43.8 GiB required, the largest model 15.8 GiB. Its name
        // ("GPU, 48 GB and more", tools/model-feed/feed-sets.json) is the class these figures fit.
        FeedSetComponent Listed(string role, string package, long memory) => new() { Role = role, Model = package, Package = package, Size = 1, Memory = memory };
        var large = FeedSetListing.WithTotals(Set("rag-gpu-large", FeedSetDevices.Gpu,
            Listed(FeedSetRoles.Embedding, "qwen3-embedding-4b.bf16", 16_841_471_426),
            Listed(FeedSetRoles.Reranker, "qwen3-reranker-4b.bf16", 16_994_180_341),
            Listed(FeedSetRoles.DocumentParser, "glm-ocr.bf16", 4_000_000_000),
            Listed(FeedSetRoles.Captioner, "gemma4-e4b.qat-q4-0", 7_471_120_750),
            Listed(FeedSetRoles.SpeechRecognition, "whisper-large-v3-turbo.q8-0", 1_687_931_410),
            Listed(FeedSetRoles.Generation, "gemma4-e4b.qat-q4-0", 7_471_120_750) with { Optional = true }));
        Assert.Equal(46_994_703_927, large.RequiredMemory);
        Assert.Equal(large.RequiredMemory, large.Memory);

        static SetHardware Gpus(int count, long gib) => new() { GpuMemoryBytes = count * gib * GiB, LargestGpuMemoryBytes = gib * GiB };
        var on32 = FeedSetSelector.Evaluate(large, Gpus(1, 32));
        Assert.False(on32.Fits);
        Assert.Contains(on32.Reasons, reason => reason.Contains("43.8 GiB of GPU memory", StringComparison.Ordinal));
        Assert.True(FeedSetSelector.Evaluate(large, Gpus(1, 48)).Fits);
        Assert.True(FeedSetSelector.Evaluate(large, Gpus(2, 24)).Fits);
        Assert.False(FeedSetSelector.Evaluate(large, Gpus(3, 12)).Fits);

        var name = System.Text.Json.JsonDocument.Parse(File.ReadAllText(FeedSetsPath()), new System.Text.Json.JsonDocumentOptions { CommentHandling = System.Text.Json.JsonCommentHandling.Skip })
            .RootElement.GetProperty("sets").EnumerateArray().First(set => set.GetProperty("id").GetString() == "rag-gpu-large").GetProperty("name").GetString();
        Assert.Contains("48 GB", name, StringComparison.Ordinal);
    }

    private static string FeedSetsPath()
    {
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            var path = Path.Combine(folder.FullName, "tools", "model-feed", "feed-sets.json");
            if (File.Exists(path))
            {
                return path;
            }
        }

        throw new FileNotFoundException("tools/model-feed/feed-sets.json");
    }

    [Fact]
    public async Task Selector_SkipsSetsWithPackagesTheHostCannotInstall()
    {
        using var feed = new TestFeed();
        await feed.PublishAsync(
            await feed.StageAsync("new.f32", "1.0.0", size: 100, customize: Variant("new", "f32", 100, 100, recommended: true, engine: ">=9.0.0")),
            await feed.StageAsync("old.f32", "1.0.0", size: 100, customize: Variant("old", "f32", 100, 100, recommended: true)));
        FeedModelSet[] definitions = [Set("first", FeedSetDevices.Gpu, Component(FeedSetRoles.Embedding, "new")), Set("second", FeedSetDevices.Gpu, Component(FeedSetRoles.Embedding, "old"))];
        await feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, new FeedPublishOptions { Sets = definitions }, TestContext.Current.CancellationToken);
        var client = feed.Client();
        var listing = await client.GetSetListingAsync(await client.GetSnapshotAsync(TestContext.Current.CancellationToken), TestContext.Current.CancellationToken);

        var hardware = new SetHardware { GpuMemoryBytes = GiB, LargestGpuMemoryBytes = GiB, SystemMemoryBytes = GiB };
        var environment = new CompatibilityEnvironment { EngineVersion = SemanticVersion.Parse("1.0.0") };
        var fits = FeedSetSelector.Evaluate(listing, FeedSetPurposes.Rag, hardware, environment);
        Assert.False(fits[0].Fits);
        Assert.Contains(fits[0].Reasons, reason => reason.StartsWith("new.f32", StringComparison.Ordinal));
        Assert.Equal("second", FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, hardware, environment)!.Set.Id);
        Assert.Equal("first", FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, hardware)!.Set.Id);
    }
}
