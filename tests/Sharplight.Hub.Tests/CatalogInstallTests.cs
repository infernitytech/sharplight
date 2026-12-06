using Sharplight.CatalogTool;
using Sharplight.Hub.Catalog;
using Sharplight.Models;
using Sharplight.Package;

namespace Sharplight.Hub.Tests;

public sealed class CatalogInstallTests : IDisposable
{
    private const string VaeCommit = "fedcba9876543210fedcba9876543210fedcba98";

    private readonly FakeHub _hub = new();
    private readonly TempDirectory _directory = new();
    private readonly HttpClient _http;
    private readonly ModelStore _store;
    private readonly List<(string Primary, IReadOnlyList<KeyValuePair<string, string>> Auxiliary)> _conversions = [];

    public CatalogInstallTests()
    {
        _hub.Add("owner/Model-GGUF").WithSize("Model-Q4_K_M.gguf", 20_000).WithSize("Model-Q8_0.gguf", 40_000).With("README.md", "readme");
        _hub.Add("owner/Pipeline", commit: VaeCommit).WithSize("vae/diffusion_pytorch_model.safetensors", 3_000).With("vae/config.json", "{}")
            .WithSize("unet/diffusion_pytorch_model.safetensors", 9_000);
        _http = _hub.CreateClient();
        _store = new ModelStore(_directory.Path);
    }

    public void Dispose()
    {
        _http.Dispose();
        _hub.Dispose();
        _directory.Dispose();
    }

    [Fact]
    public async Task InstallDownloadsThePinnedFilesAndBuildsTheCompanionsIn()
    {
        var entry = await EntryAsync();
        var plan = CatalogInstallPlan.For(entry, entry.Variants[0]);

        var result = await CreatePuller().PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        var manifest = result.Manifest;
        Assert.Equal("model/q8-0-gguf", manifest.Catalog);
        Assert.Equal("Q8_0", manifest.Tag);
        Assert.Equal(CatalogSamples.Commit, manifest.Commit);
        Assert.Equal(40_000 + 3_000 + 2, result.DownloadedBytes);
        Assert.True(File.Exists(manifest.PackagePath));
        Assert.Contains(manifest.SourceFiles, file => file.Path == "companions/vae/Pipeline/vae/diffusion_pytorch_model.safetensors");
        var (primary, auxiliary) = Assert.Single(_conversions);
        Assert.EndsWith(Path.Combine("Model-GGUF", "Model-Q8_0.gguf"), primary, StringComparison.Ordinal);
        var (role, path) = Assert.Single(auxiliary);
        Assert.Equal("vae", role);
        Assert.EndsWith(Path.Combine("vae", "Pipeline", "vae", "diffusion_pytorch_model.safetensors"), path, StringComparison.Ordinal);
        Assert.DoesNotContain(_hub.Requests, request => request.RequestUri!.AbsolutePath.StartsWith("/api/", StringComparison.Ordinal));
        Assert.True(plan.IsInstalledAs(manifest));
    }

    [Fact]
    public async Task SecondInstallOfTheSameVariantIsUpToDate()
    {
        var entry = await EntryAsync();
        var plan = CatalogInstallPlan.For(entry, entry.Variants[0]);
        var puller = CreatePuller();
        await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);
        _hub.Requests.Clear();

        var again = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        Assert.True(again.UpToDate);
        Assert.Empty(_hub.Requests);
        Assert.Single(_conversions);
    }

    [Fact]
    public async Task ChangedFileIsRejectedByItsChecksum()
    {
        var entry = await EntryAsync();
        var variant = entry.Variants[0] with { Files = [entry.Variants[0].Files[0] with { Sha256 = CatalogSamples.Sha }] };
        entry = entry with { Variants = [variant] };

        await Assert.ThrowsAsync<HubException>(() => CreatePuller().PullAsync(CatalogInstallPlan.For(entry, variant), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Empty(_store.List());
        Assert.Empty(_conversions);
    }

    [Fact]
    public async Task GatedEntryWithoutTokenSaysWhatToDo()
    {
        var entry = await EntryAsync() with { Gated = true };

        var error = await Assert.ThrowsAsync<HubException>(() => CreatePuller().PullAsync(CatalogInstallPlan.For(entry, entry.Variants[0]), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Contains($"Accept the terms on {FakeHub.Endpoint}owner/Model-GGUF,", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task CompanionWithSeveralRolesIsDownloadedOnceAndPassedInEach()
    {
        var entry = await EntryAsync();
        entry = entry with { Companions = [entry.Companions[0] with { Role = "text-encoder", AdditionalRoles = ["vae"] }] };

        var result = await CreatePuller().PullAsync(CatalogInstallPlan.For(entry, entry.Variants[0]), cancellationToken: TestContext.Current.CancellationToken);

        var (_, auxiliary) = Assert.Single(_conversions);
        Assert.Equal(["text-encoder", "vae"], auxiliary.Select(pair => pair.Key));
        Assert.Single(auxiliary.Select(pair => pair.Value).Distinct());
        Assert.Equal(2, result.Manifest.SourceFiles.Count(file => file.Path.StartsWith("companions/", StringComparison.Ordinal)));
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
    }

    /// <summary>
    /// A PyTorch folder variant (SeedVR2 7B: the DiT and VAE of one repository, the text embeddings of another) is downloaded into one
    /// folder that the importer opens, recorded as a PyTorch model and converted without auxiliary roles.
    /// </summary>
    [Fact]
    public async Task PyTorchFolderVariant_WithFilesOfAnotherRepository_IsConvertedAsOneFolder()
    {
        _hub.Add("owner/SeedVR2-7B").WithSize("seedvr2_ema_7b.pth", 30_000).WithSize("seedvr2_ema_7b_sharp.pth", 30_000).WithSize("ema_vae.pth", 3_000).With("README.md", "readme");
        _hub.Add("owner/SeedVR2-3B", commit: VaeCommit).WithSize("seedvr2_ema_3b.pth", 12_000).WithSize("pos_emb.pt", 1_100).WithSize("neg_emb.pt", 1_200)
            .WithSize("apex-0.1-cp39-cp39-linux_x86_64.whl", 2_000);
        var variant = new CatalogVariant
        {
            Id = "official", Label = "Official checkpoint (F32)", Format = ModelFormats.PyTorch, Repository = "owner/SeedVR2-7B",
            Include = ["seedvr2_ema_7b.pth", "ema_vae.pth"], Companions = ["text-embeddings"],
        };
        var companion = new CatalogCompanion
        {
            Id = "text-embeddings", Role = "text-encoder", Label = "Text embeddings", Repository = "owner/SeedVR2-3B", Include = ["pos_emb.pt", "neg_emb.pt"],
            IntoVariantFolder = true,
        };
        var catalog = CatalogSamples.Catalog(CatalogSamples.Entry("seedvr2-7b", variant) with { Kind = "video-enhancement", Companions = [companion] });
        var entry = (await new CatalogResolver(new HubClient(_http, _hub.Options()), _ => { }).ResolveAsync(catalog, ResolveMode.Missing, null, TestContext.Current.CancellationToken)).Entries[0];
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        var plan = CatalogInstallPlan.For(entry, entry.Variants[0]);
        List<string>? converted = null;
        IReadOnlyList<KeyValuePair<string, string>>? roles = null;
        var options = _hub.Options();
        var puller = new ModelPuller(new HubClient(_http, options), new FileDownloader(_http, options), _store, TestHost.Packages)
        {
            FreeSpace = _ => 1L << 40,
            CompositeConverter = (primary, auxiliary, destination, _) =>
            {
                converted = [.. Directory.GetFiles(primary).Select(path => Path.GetFileName(path)).Order(StringComparer.Ordinal)];
                roles = auxiliary;
                Assert.True(new Sharplight.Import.SeedVr.SeedVrImporter().CanOpen(primary));
                File.WriteAllText(destination, "package");
                return new ConversionResult(destination, "SeedVR2-7B", "seedvr", "seedvr", 4, 1, 7, TimeSpan.Zero, TimeSpan.Zero, 0, 0, "seedvr");
            },
        };

        var result = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(ModelFormat.PyTorch, result.Manifest.Format);
        Assert.Empty(roles!);
        Assert.Equal(["ema_vae.pth", "neg_emb.pt", "pos_emb.pt", "seedvr2_ema_7b.pth"], converted);
        Assert.Equal(["SeedVR2-7B/ema_vae.pth", "SeedVR2-7B/neg_emb.pt", "SeedVR2-7B/pos_emb.pt", "SeedVR2-7B/seedvr2_ema_7b.pth"],
            result.Manifest.SourceFiles.Select(file => file.Path).Order(StringComparer.Ordinal));
    }

    /// <summary>
    /// A LeRobot pi0 policy ships without PaliGemma's tokenizer (#1907): a <see cref="CatalogCompanion.TokenizerRole"/> companion of the gated
    /// PaliGemma repository puts the tokenizer files into the policy's folder. The resolver records which set is gated, so an install
    /// without a token names the tokenizer's repository (the policy's own is open); with a token the files land beside the weights.
    /// </summary>
    [Fact]
    public async Task GatedTokenizerCompanion_GoesIntoThePolicyFolder_AndNamesItsRepositoryWithoutAToken()
    {
        _hub.Add("lerobot/pi0_tiny").With("config.json", "{}").WithSize("model.safetensors", 8_000).With("README.md", "readme");
        _hub.Add("google/paligemma-tiny", commit: VaeCommit, gated: true).WithSize("tokenizer.json", 4_000).With("tokenizer_config.json", "{}")
            .With("special_tokens_map.json", "{}").WithSize("tokenizer.model", 2_000).WithSize("model.safetensors", 9_000);
        var variant = new CatalogVariant
        {
            Id = "f32-safetensors", Label = "F32 safetensors", Format = ModelFormats.Safetensors, Repository = "lerobot/pi0_tiny",
            Include = ["config.json", "model.safetensors"], Companions = ["tokenizer"], Requires = [CatalogHostFeatures.Tokenizer],
        };
        var companion = new CatalogCompanion
        {
            Id = "tokenizer", Role = CatalogCompanion.TokenizerRole, Label = "PaliGemma tokenizer", Repository = "google/paligemma-tiny",
            Include = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"], IntoVariantFolder = true,
        };
        var catalog = CatalogSamples.Catalog(CatalogSamples.Entry("pi0-tiny", variant) with { Kind = "robot-action", Companions = [companion] });
        var entry = (await new CatalogResolver(new HubClient(_http, _hub.Options()), _ => { }).ResolveAsync(catalog, ResolveMode.Missing, null, TestContext.Current.CancellationToken)).Entries[0];
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        Assert.True(entry.Gated);
        Assert.Null(entry.Variants[0].Gated);
        Assert.True(entry.Companions[0].Gated);
        var plan = CatalogInstallPlan.For(entry, entry.Variants[0]);
        Assert.Empty(plan.MissingFeatures);

        var error = await Assert.ThrowsAsync<HubException>(() => CreatePuller().PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken));
        Assert.Contains($"Accept the terms on {FakeHub.Endpoint}google/paligemma-tiny,", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("lerobot/pi0_tiny", error.Message, StringComparison.Ordinal);

        string[]? converted = null;
        IReadOnlyList<KeyValuePair<string, string>>? roles = null;
        var options = _hub.Options(token: "token");
        var puller = new ModelPuller(new HubClient(_http, options), new FileDownloader(_http, options), _store, TestHost.Packages)
        {
            FreeSpace = _ => 1L << 40,
            CompositeConverter = (primary, auxiliary, destination, _) =>
            {
                converted = [.. Directory.GetFiles(primary).Select(path => Path.GetFileName(path)).Order(StringComparer.Ordinal)];
                roles = auxiliary;
                File.WriteAllText(destination, "package");
                return new ConversionResult(destination, "pi0_tiny", "pi0", "pi0", 4, 1, 7, TimeSpan.Zero, TimeSpan.Zero, 0, 0, "pi0");
            },
        };

        var result = await puller.PullAsync(plan, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Empty(roles!);
        Assert.Equal(["config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], converted!);
        Assert.Equal(5, result.Manifest.SourceFiles.Count);
    }

    /// <summary>
    /// The installed folder of a pi0 policy with the committed <c>pi0-libero</c> entry's tokenizer companion imports (#1908): the tiny random
    /// pi0 (<c>tools/vla-reference/mk_tiny_pi0.py</c>, artifact <c>models/tiny-pi0-issue-1805.tar.gz</c> in <c>~/models/vla/tiny-pi0</c>; its
    /// tokenizer files are PaliGemma's) is served without its tokenizer, PaliGemma's files from a gated repository, and the real converter
    /// builds the package. Without the companion the same policy fails with the importer's missing-tokenizer message.
    /// </summary>
    [Fact]
    public async Task Pi0TokenizerCompanion_MakesTheInstalledPolicyFolderImport()
    {
        string tiny = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "vla", "tiny-pi0");
        Assert.SkipUnless(File.Exists(Path.Combine(tiny, "model.safetensors")) && File.Exists(Path.Combine(tiny, "tokenizer.json")),
            "tiny-pi0 not available (artifact models/tiny-pi0-issue-1805.tar.gz)");
        var committed = VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory), CatalogPaths.Catalog)));
        var libero = committed.Entries.Single(model => model.Id == "pi0-libero");
        var tokenizer = Assert.Single(libero.Companions);
        Assert.True(libero.Gated);
        Assert.Equal([tokenizer.Id], libero.Variants[0].Companions);
        Assert.Equal([CatalogHostFeatures.Tokenizer], libero.Variants[0].Requires);

        string[] policyFiles = [.. Directory.GetFiles(tiny).Select(path => Path.GetFileName(path))
            .Where(name => name is "config.json" or "model.safetensors" or "train_config.json" || name.StartsWith("policy_", StringComparison.Ordinal))];
        var policy = _hub.Add("lerobot/pi0_tiny");
        foreach (string name in policyFiles)
        {
            policy.With(name, await File.ReadAllBytesAsync(Path.Combine(tiny, name), TestContext.Current.CancellationToken));
        }

        var paligemma = _hub.Add("google/paligemma-tiny", commit: VaeCommit, gated: true);
        foreach (string name in tokenizer.Include)
        {
            paligemma.With(name, await File.ReadAllBytesAsync(Path.Combine(tiny, name), TestContext.Current.CancellationToken));
        }

        paligemma.With("tokenizer.model", await File.ReadAllBytesAsync(Path.Combine(tiny, "tokenizer.model"), TestContext.Current.CancellationToken));
        var variant = libero.Variants[0] with
        {
            Repository = "lerobot/pi0_tiny", Revision = "", Include = policyFiles, Files = [], Primary = "", MemoryBytes = 0,
        };
        var companion = tokenizer with { Repository = "google/paligemma-tiny", Revision = "", Files = [], Primary = "", Gated = null };
        var catalog = CatalogSamples.Catalog(libero with { Id = "pi0-tiny", Gated = false, Variants = [variant], Companions = [companion] });
        var entry = (await new CatalogResolver(new HubClient(_http, _hub.Options(token: "token")), _ => { })
            .ResolveAsync(catalog, ResolveMode.Missing, null, TestContext.Current.CancellationToken)).Entries[0];
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        var options = _hub.Options(token: "token");
        var puller = new ModelPuller(new HubClient(_http, options), new FileDownloader(_http, options), _store, TestHost.Packages) { FreeSpace = _ => 1L << 40 };

        var bare = entry with { Variants = [entry.Variants[0] with { Companions = [], Requires = [] }], Companions = [] };
        var error = await Assert.ThrowsAsync<HubException>(() => puller.PullAsync(CatalogInstallPlan.For(bare, bare.Variants[0]), cancellationToken: TestContext.Current.CancellationToken));
        Assert.Contains("no tokenizer.json", error.Message, StringComparison.Ordinal);

        var result = await puller.PullAsync(CatalogInstallPlan.For(entry, entry.Variants[0]), cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal("pi0", result.Manifest.Architecture);
        Assert.True(File.Exists(result.Manifest.PackagePath));
        Assert.Equal(policyFiles.Length + tokenizer.Include.Count, result.Manifest.SourceFiles.Count);
    }

    /// <summary>
    /// A GLiNER variant (no tokenizer of its own) with its backbone's config and tokenizer as a companion beside its folder: both land in
    /// sibling folders named like their repositories (where <c>GlinerImporter</c> looks for the backbone) and nothing is passed in a role.
    /// </summary>
    [Fact]
    public async Task CompanionBesideTheVariantFolder_IsASiblingFolderNamedLikeItsRepository()
    {
        _hub.Add("urchade/gliner_small-v2.1").With("gliner_config.json", "{}").WithSize("pytorch_model.bin", 6_000).With("README.md", "readme");
        _hub.Add("microsoft/deberta-v3-small", commit: VaeCommit).With("config.json", "{}").WithSize("spm.model", 2_000).WithSize("pytorch_model.bin", 9_000);
        var variant = new CatalogVariant
        {
            Id = "f32-pytorch", Label = "F32 PyTorch", Format = ModelFormats.PyTorch, Repository = "urchade/gliner_small-v2.1",
            Include = ["gliner_config.json", "pytorch_model.bin"], Companions = ["backbone"],
        };
        var companion = new CatalogCompanion
        {
            Id = "backbone", Role = "text-encoder", Label = "DeBERTa-v3 tokenizer", Repository = "microsoft/deberta-v3-small",
            Include = ["config.json", "spm.model"], BesideVariantFolder = true,
        };
        var catalog = CatalogSamples.Catalog(CatalogSamples.Entry("gliner-small", variant) with { Kind = "entity-extraction", Companions = [companion] });
        var entry = (await new CatalogResolver(new HubClient(_http, _hub.Options()), _ => { }).ResolveAsync(catalog, ResolveMode.Missing, null, TestContext.Current.CancellationToken)).Entries[0];
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        string? primary = null;
        string[]? sibling = null;
        IReadOnlyList<KeyValuePair<string, string>>? roles = null;
        var options = _hub.Options();
        var puller = new ModelPuller(new HubClient(_http, options), new FileDownloader(_http, options), _store, TestHost.Packages)
        {
            FreeSpace = _ => 1L << 40,
            CompositeConverter = (path, auxiliary, destination, _) =>
            {
                primary = path;
                roles = auxiliary;
                string backbone = Path.Combine(Path.GetDirectoryName(path)!, "deberta-v3-small");
                sibling = Directory.Exists(backbone) ? [.. Directory.GetFiles(backbone).Select(file => Path.GetFileName(file)).Order(StringComparer.Ordinal)] : [];
                File.WriteAllText(destination, "package");
                return new ConversionResult(destination, "gliner_small-v2.1", "gliner", "gliner", 4, 1, 7, TimeSpan.Zero, TimeSpan.Zero, 0, 0, "gliner");
            },
        };

        var result = await puller.PullAsync(CatalogInstallPlan.For(entry, entry.Variants[0]), cancellationToken: TestContext.Current.CancellationToken);

        Assert.Empty(roles!);
        Assert.Equal("gliner_small-v2.1", Path.GetFileName(primary));
        Assert.Equal(["config.json", "spm.model"], sibling!);
        Assert.Equal(["deberta-v3-small/config.json", "deberta-v3-small/spm.model", "gliner_small-v2.1/gliner_config.json", "gliner_small-v2.1/pytorch_model.bin"],
            result.Manifest.SourceFiles.Select(file => file.Path).Order(StringComparer.Ordinal));

        // Both placements at once, or a sibling folder with the variant folder's name, are refused.
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Companions = [entry.Companions[0] with { IntoVariantFolder = true }] })),
            problem => problem.Contains("exclude each other", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Companions = [entry.Companions[0] with { Repository = "other/gliner_small-v2.1" }] })),
            problem => problem.Contains("variant folder's name", StringComparison.Ordinal));
    }

    [Fact]
    public void StoreTagFollowsThePullNaming()
    {
        var gguf = CatalogSamples.Variant() with { Quantization = "Q8_0" };
        var folder = CatalogSamples.Variant("bf16-safetensors") with { Format = ModelFormats.Safetensors, Repository = "owner/Model" };
        var single = CatalogSamples.Variant("single-file") with { Format = ModelFormats.SingleFile, Repository = "owner/Model" };
        var entry = CatalogSamples.Entry("model", gguf, folder, single);

        Assert.Equal("owner/Model-GGUF:Q8_0", CatalogInstallPlan.For(entry, gguf).Reference.ToString());
        Assert.Equal("owner/Model:bf16-safetensors", CatalogInstallPlan.For(entry, folder).Reference.ToString());
        Assert.Equal("owner/Model", CatalogInstallPlan.For(CatalogSamples.Entry("other", folder), folder).Reference.ToString());
        Assert.Throws<ArgumentException>(() => CatalogInstallPlan.For(CatalogSamples.Entry("x"), folder));
    }

    /// <summary>A Q8_0 entry with a VAE companion, resolved against the fake Hub (so sizes and checksums are the served ones).</summary>
    private async Task<CatalogEntry> EntryAsync()
    {
        var variant = new CatalogVariant
        {
            Id = "q8-0-gguf", Label = "Q8_0 GGUF", Format = "gguf", Quantization = "Q8_0", Repository = "owner/Model-GGUF", Tag = "Q8_0", Companions = ["vae"],
        };
        var companion = new CatalogCompanion
        {
            Id = "vae", Role = "vae", Label = "VAE", Repository = "owner/Pipeline", Include = ["vae/*"], Primary = "vae/diffusion_pytorch_model.safetensors",
        };
        var catalog = CatalogSamples.Catalog(CatalogSamples.Entry("model", variant) with { Companions = [companion] });
        var resolved = await new CatalogResolver(new HubClient(_http, _hub.Options()), _ => { }).ResolveAsync(catalog, ResolveMode.Missing, null, TestContext.Current.CancellationToken);
        _hub.Requests.Clear();
        return resolved.Entries[0];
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
        Assert.True(File.Exists(primary));
        Assert.All(auxiliary, pair => Assert.True(File.Exists(pair.Value)));
        _conversions.Add((primary, auxiliary));
        File.WriteAllText(destination, "package");
        return new ConversionResult(destination, "Model", "decoder", "gguf", 1, 1, 7, TimeSpan.Zero, TimeSpan.Zero, 0, 0, "flux");
    }
}
