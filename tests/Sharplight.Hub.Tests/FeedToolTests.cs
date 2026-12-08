using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.CatalogTool;
using Sharplight.FeedTool;
using Sharplight.Graph;
using Sharplight.Hub.Catalog;
using Sharplight.ModelFeed;
using Sharplight.ModelFeed.Publishing;
using Sharplight.ModelFeed.Signing;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Hub.Tests;

public sealed class FeedToolTests
{
    private static readonly string s_root = CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory);

    private static VerifiedCatalog Catalog() => VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(s_root, CatalogPaths.Catalog)));

    private static FeedDefinition Definition() =>
        JsonSerializer.Deserialize(File.ReadAllBytes(Path.Combine(s_root, FeedToolPaths.Models)), FeedToolJsonContext.Default.FeedDefinition)!;

    private static FeedBuildPlan Plan(string packageId) => Definition().Plans(Catalog()).Single(plan => plan.PackageId == packageId);

    private static FeedOverlay Overlay() =>
        JsonSerializer.Deserialize(File.ReadAllBytes(Path.Combine(s_root, FeedToolPaths.Overlay)), FeedToolJsonContext.Default.FeedOverlay)!;

    [Fact]
    public void Overlay_NamesOnlyFeedPackages()
    {
        var definition = Definition();
        var ids = definition.Plans(Catalog()).Select(plan => plan.PackageId).ToHashSet(StringComparer.Ordinal);
        var overlay = Overlay();
        Assert.All(overlay.Packages.Keys, id => Assert.Contains(id, ids));
        Assert.All(overlay.Packages.Values.Concat(overlay.Models.Values).SelectMany(package => package.Dependencies), dependency => Assert.Contains(dependency.Id, ids));
        var models = definition.Models.Select(model => model.Id).ToHashSet(StringComparer.Ordinal);
        Assert.All(overlay.Models.Keys, id => Assert.Contains(id, models));
    }

    [Fact]
    public void Definition_IsValid_AndItsIdsNameNoFileFormat()
    {
        var plans = Definition().Plans(Catalog());
        Assert.NotEmpty(plans);
        Assert.Equal(plans.Count, plans.Select(plan => plan.PackageId).Distinct(StringComparer.Ordinal).Count());
        Assert.All(plans, plan =>
        {
            Assert.DoesNotContain("gguf", plan.PackageId, StringComparison.Ordinal);
            Assert.DoesNotContain("safetensors", plan.PackageId, StringComparison.Ordinal);
            Assert.DoesNotContain("whispercpp", plan.PackageId, StringComparison.Ordinal);
            Assert.Equal($"{plan.ModelId}.{plan.VariantId}", plan.PackageId);
        });
        Assert.Contains(plans, plan => plan.PackageId == "gemma4-e4b.q4-k-m" && plan.Quantize?.Name == "Q4_K_M" && plan.Recommended);

        // The publish request names only defined models and packages (entries: model, model:variant or package id), and unlists none of them.
        using var request = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(s_root, "tools/model-feed/publish-request.json")));
        var ids = plans.Select(plan => plan.PackageId).ToHashSet(StringComparer.Ordinal);
        var models = plans.Select(plan => plan.ModelId).ToHashSet(StringComparer.Ordinal);
        var names = models.Concat(ids).Concat(plans.Select(plan => $"{plan.ModelId}:{plan.VariantId}")).ToHashSet(StringComparer.Ordinal);
        Assert.All(request.RootElement.GetProperty("entries").EnumerateArray(), entry => Assert.Contains(entry.GetString()!, names));
        Assert.All(request.RootElement.GetProperty("promote").EnumerateArray(), promoted => Assert.Contains(promoted.GetString()!.Split('@')[0], ids));
        Assert.All(request.RootElement.GetProperty("unlist").EnumerateArray(), unlisted => Assert.DoesNotContain(unlisted.GetString()!.Split('@')[0], ids));
    }

    [Fact]
    public void Definition_RejectsFormatsInIds_UnknownSources_AndImportanceMixes()
    {
        var catalog = Catalog();
        FeedDefinition One(string model, FeedVariantDefinition variant) => new()
        {
            Models = [new FeedModelDefinition { Id = model, Entry = "gemma-4-e2b-it", Source = "bf16-safetensors", Variants = [variant with { Recommended = true }] }],
        };

        Assert.Empty(One("gemma4-e2b", new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M" }).Validate(catalog));
        Assert.Contains(One("gemma4-e2b", new FeedVariantDefinition { Id = "q4-k-m-gguf" }).Validate(catalog), problem => problem.Contains("file format", StringComparison.Ordinal));
        Assert.Contains(One("gemma4-e2b.safetensors", new FeedVariantDefinition { Id = "bf16" }).Validate(catalog), problem => problem.Contains("file format", StringComparison.Ordinal));
        Assert.Contains(One("gemma4-e2b", new FeedVariantDefinition { Id = "x", Source = "nope" }).Validate(catalog), problem => problem.Contains("no variant 'nope'", StringComparison.Ordinal));
        Assert.Contains(One("gemma4-e2b", new FeedVariantDefinition { Id = "iq2", Quantize = "IQ2_XXS" }).Validate(catalog), problem => problem.Contains("importance matrix", StringComparison.Ordinal));
        // Calibration: opt-in for quantized variants; it lets mixes that need an importance matrix through.
        Assert.Empty(One("gemma4-e2b", new FeedVariantDefinition { Id = "iq2", Quantize = "IQ2_XXS", Calibrate = true }).Validate(catalog));
        Assert.Empty(One("gemma4-e2b", new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M", Calibrate = true }).Validate(catalog));
        Assert.Contains(One("gemma4-e2b", new FeedVariantDefinition { Id = "bf16", Calibrate = true }).Validate(catalog), problem => problem.Contains("'calibrate' is only for variants Sharplight quantizes", StringComparison.Ordinal));
        Assert.Contains(One("gemma4-e2b", new FeedVariantDefinition { Id = "q9", Quantize = "Q9_X" }).Validate(catalog), problem => problem.Contains("not a quantization mix", StringComparison.Ordinal));
        // A comparison note is for weights Sharplight quantized (a source's own verification is the catalog's), and it must say something.
        Assert.Empty(One("gemma4-e2b", new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M", Verified = "KL 0.02." }).Validate(catalog));
        Assert.Contains(One("gemma4-e2b", new FeedVariantDefinition { Id = "bf16", Verified = "KL 0." }).Validate(catalog), problem => problem.Contains("only for variants Sharplight quantizes", StringComparison.Ordinal));
        Assert.Contains(One("gemma4-e2b", new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M", Verified = " " }).Validate(catalog), problem => problem.Contains("needs a note", StringComparison.Ordinal));
    }

    [Fact]
    public void Manifest_OfAComparedQuantizedVariant_KeepsTheSourceLevel_AndCarriesTheNote()
    {
        const string Note = "PPL 12.6 vs 12.4 (BF16), mean KL 0.021 on 8,192 tokens; llama.cpp's Q4_K_M: PPL 12.6, KL 0.021.";
        var catalog = Catalog();
        FeedBuildPlan PlanOf(FeedVariantDefinition variant) => new FeedDefinition
        {
            Models = [new FeedModelDefinition { Id = "gemma4-e2b", Entry = "gemma-4-e2b-it", Source = "bf16-safetensors", Variants = [variant with { Recommended = true }] }],
        }.Plans(catalog).Single();

        var compared = ManifestFactory.Verification(PlanOf(new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M", Verified = Note }));
        Assert.Equal("verified", compared.Level);
        Assert.StartsWith("Quantized by Sharplight to Q4_K_M", compared.Summary, StringComparison.Ordinal);
        Assert.Contains($"compared with the source: {Note} Source: ", compared.Summary, StringComparison.Ordinal);
        Assert.DoesNotContain("not compared", compared.Summary, StringComparison.Ordinal);

        var uncompared = ManifestFactory.Verification(PlanOf(new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M" }));
        Assert.Equal("partial", uncompared.Level);
        Assert.Contains("not compared with the reference", uncompared.Summary, StringComparison.Ordinal);
    }

    [Fact]
    public void QuantizedVariant_KeepsTheMultimodalTowers()
    {
        // #2136: the towers stay at the source type (llama.cpp's separate BF16 / F16 mmproj), the language model follows the mix.
        var plan = new FeedDefinition
        {
            Models = [new FeedModelDefinition { Id = "gemma4-e2b", Entry = "gemma-4-e2b-it", Source = "bf16-safetensors", Variants = [new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M", Recommended = true }] }],
        }.Plans(Catalog()).Single();
        var overrides = plan.QuantizeOptions().Overrides;
        DataType? Kept(string name) => overrides.First(o => o.Pattern.IsMatch(name)).Type;
        Assert.Null(Kept("vision.layers.0.attention.q.weight"));
        Assert.Null(Kept("vision.merger.out.weight"));
        Assert.Null(Kept("audio.layers.0.mlp.up.weight"));
        Assert.DoesNotContain(overrides, o => o.Pattern.IsMatch("layers.0.attention.q.weight") || o.Pattern.IsMatch("token_embedding.weight"));
    }

    [Fact]
    public void CalibratedVariant_RecordsTheImportanceMatrix_InProvenanceAndSummary()
    {
        var catalog = Catalog();
        FeedBuildPlan PlanOf(FeedVariantDefinition variant) => new FeedDefinition
        {
            Models = [new FeedModelDefinition { Id = "gemma4-e2b", Entry = "gemma-4-e2b-it", Source = "bf16-safetensors", Variants = [variant with { Recommended = true }] }],
        }.Plans(catalog).Single();

        var plain = PlanOf(new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M" });
        var calibrated = PlanOf(new FeedVariantDefinition { Id = "q4-k-m", Quantize = "Q4_K_M", Calibrate = true });
        Assert.False(plain.Calibrate);
        Assert.True(calibrated.Calibrate);
        Assert.Null(plain.QuantizeOptions().Importance);
        Assert.Throws<InvalidOperationException>(() => calibrated.QuantizeOptions());
        var importance = new ImportanceCalibrationResult
        {
            Text = "wikitext-2-train-600k.txt",
            Sha256 = new string('c', 64),
            Chunks = 128,
            Chunk = 512,
            Device = "cpu:0",
            Importance = new Dictionary<string, float[]> { ["layers.0.mlp.down_proj.weight"] = [1f, 2f] },
        };
        Assert.Same(importance.Importance, calibrated.QuantizeOptions(importance.Importance).Importance);

        Assert.Contains("no importance matrix", ManifestFactory.Verification(plain).Summary, StringComparison.Ordinal);
        var summary = ManifestFactory.Verification(calibrated, importance).Summary;
        Assert.StartsWith("Quantized by Sharplight to Q4_K_M (llama-quantize's rules, importance matrix from wikitext-2-train-600k.txt, 128 x 512 tokens)", summary, StringComparison.Ordinal);
        Assert.DoesNotContain("no importance matrix", summary, StringComparison.Ordinal);

        var inspection = new CatalogPackageInspection("Gemma 4 E2B", "text-generation", "gemma4", 131_072, 5_000_000_000, 3_000_000_000, 3, true);
        var file = new PackageFile { Name = "gemma4-e2b.q4-k-m.1.0.0.slm", Role = PackageFileRoles.Package, Size = 1000, Sha256 = new string('a', 64) };
        var options = ManifestFactory.Create(calibrated, inspection, file, "1.0.0", null, "0.6.1-alpha", null, DateTimeOffset.UnixEpoch, importance).Provenance!.Converter!.Options;
        Assert.Equal("Q4_K_M", options["quantize"]);
        Assert.Equal("wikitext-2-train-600k.txt", options["imatrix"]);
        Assert.Equal(new string('c', 64), options["imatrix.sha256"]);
        Assert.Equal("128x512", options["imatrix.chunks"]);
        Assert.Equal("cpu:0", options["imatrix.device"]);
        Assert.DoesNotContain("imatrix", ManifestFactory.Create(plain, inspection, file, "1.0.0", null, "0.6.1-alpha", null, DateTimeOffset.UnixEpoch).Provenance!.Converter!.Options.Keys);
    }

    [Fact]
    public void CalibrationText_IsCommitted_AndNotTheQualityCheckText()
    {
        var text = File.ReadAllText(Path.Combine(s_root, FeedToolPaths.CalibrationText));
        Assert.True(text.Length > 500_000);
        Assert.StartsWith(" = Valkyria Chronicles III = ", text, StringComparison.Ordinal);
        // The wikitext-2 test split, which the quality check scores, starts with this article.
        Assert.DoesNotContain(" = Robert Boulter = ", text, StringComparison.Ordinal);
    }

    [Fact]
    public void CalibrationDevice_AutoPicksTheCpuWithoutCuda_AndRejectsMalformedSpecs()
    {
        using var services = SharplightDefaults.CreateServiceProvider(collection => collection.AddCudaProvider());
        var providers = services.GetRequiredService<Sharplight.Runtime.ExecutionProviderCatalog>();
        var (provider, index) = FeedCalibration.ResolveDevice(providers, FeedCalibration.AutoDevice);
        Assert.Equal(0, index);
        Assert.Contains(provider.Name, new[] { "cpu", "cuda" });
        var cpu = FeedCalibration.ResolveDevice(providers, "cpu:0");
        Assert.Equal(("cpu", 0), (cpu.Provider.Name, cpu.Index));
        Assert.Throws<InvalidOperationException>(() => FeedCalibration.ResolveDevice(providers, "cpu"));
        Assert.Throws<InvalidOperationException>(() => FeedCalibration.ResolveDevice(providers, "nope:0"));
    }

    [Fact]
    public void Select_ExpandsModels_AndKeepsVariantsOfOneSourceTogether_WithTheUnquantizedOneLast()
    {
        var plans = Definition().Select(Catalog(), ["gemma4-e4b.qat-q4-0", "gemma4-e4b", "whisper-tiny:f16"]);
        Assert.Equal(["gemma4-e4b.qat-q4-0", "gemma4-e4b.q4-k-m", "gemma4-e4b.q6-k", "gemma4-e4b.q8-0", "gemma4-e4b.bf16", "whisper-tiny.f16"], plans.Select(plan => plan.PackageId));
        Assert.Throws<ArgumentException>(() => Definition().Select(Catalog(), ["no-such-model"]));
    }

    [Fact]
    public void Overlay_PackageEntriesOverrideTheirModelDefaults()
    {
        var overlay = new FeedOverlay
        {
            Models = new Dictionary<string, FeedOverlayPackage>
            {
                ["m"] = new() { Summary = "Model.", Languages = ["en", "de"], Dependencies = [new PackageDependency { Id = "vad", Range = "1.0.0" }] },
            },
            Packages = new Dictionary<string, FeedOverlayPackage>
            {
                ["m.q8"] = new() { Summary = "Q8.", Listed = false, Dependencies = [new PackageDependency { Id = "draft", Range = "1.0.0" }] },
            },
        };

        var q8 = overlay.For("m", "m.q8")!;
        Assert.Equal("Q8.", q8.Summary);
        Assert.Equal(["en", "de"], q8.Languages);
        Assert.Equal(["vad", "draft"], q8.Dependencies.Select(dependency => dependency.Id));
        Assert.False(q8.Listed);
        Assert.Equal("Model.", overlay.For("m", "m.q4")!.Summary);
        Assert.Null(overlay.For("other", "other.q4"));
    }

    [Fact]
    public void Overlay_RatingsMergeFieldByField_AndAreValidated()
    {
        var overlay = new FeedOverlay
        {
            Models = new Dictionary<string, FeedOverlayPackage> { ["m"] = new() { Ratings = new PackageRatings { Quality = 70, Speed = 3 } } },
            Packages = new Dictionary<string, FeedOverlayPackage>
            {
                ["m.iq2"] = new() { Ratings = new PackageRatings { Speed = 4 } },
                ["m.q8"] = new() { Summary = "Q8." },
            },
        };

        Assert.Null(overlay.Validate());
        Assert.Equal(new PackageRatings { Quality = 70, Speed = 4 }, overlay.For("m", "m.iq2")!.Ratings);
        Assert.Equal(new PackageRatings { Quality = 70, Speed = 3 }, overlay.For("m", "m.q8")!.Ratings);
        Assert.Contains("models.bad", new FeedOverlay { Models = new Dictionary<string, FeedOverlayPackage> { ["bad"] = new() { Ratings = new PackageRatings { Speed = 6 } } } }.Validate(), StringComparison.Ordinal);
        Assert.Contains("packages.bad", new FeedOverlay { Packages = new Dictionary<string, FeedOverlayPackage> { ["bad"] = new() { Ratings = new PackageRatings { Quality = -1 } } } }.Validate(), StringComparison.Ordinal);

        // The repository's overlay is valid, and its ratings reach the manifest.
        Assert.Null(Overlay().Validate());
    }

    [Fact]
    public void Overlay_RatesPublishedPackages_ByGroupAndId()
    {
        var overlay = Overlay();
        PackageManifest Published(string model, string variant) => new()
        {
            Id = $"{model}.{variant}",
            Version = "1.0.0",
            Group = new PackageGroup { Id = model, Variant = variant },
        };

        var rated = Published("qwen3.8-27b", "q4-k-m");
        Assert.Equal(80, overlay.RatingsOf(rated)?.Quality);
        Assert.Equal(PackageSpeedRatings.VeryFast, overlay.RatingsOf(Published("whisper-tiny", "q5-1"))?.Speed);
        Assert.Null(overlay.RatingsOf(Published("not-in-the-overlay", "q4")));

        // Ratings alone are no reason for a new version: listings take them from the overlay.
        Assert.True(VersionPlanner.SameMetadata(rated, rated with { Ratings = overlay.RatingsOf(rated) }));

        // Every model of the overlay is a feed model (a typo would leave it unrated).
        var models = Definition().Models.Select(model => model.Id).ToHashSet(StringComparer.Ordinal);
        Assert.All(overlay.Models.Keys, id => Assert.Contains(id, models));
    }

    [Fact]
    public void Manifest_ComesFromCatalogEntryAndOverlay()
    {
        var plan = Plan("whisper-tiny.q5-1");
        var variant = plan.Variant;
        var file = new PackageFile { Name = "whisper-tiny.q5-1.1.0.0.slm", Role = PackageFileRoles.Package, Size = 1000, Sha256 = new string('a', 64) };
        var inspection = new CatalogPackageInspection("Whisper tiny", "speech-recognition", "whisper", 448, 39_000_000, 30_000_000, 3, false);
        var manifest = ManifestFactory.Create(plan, inspection, file, "1.0.0", Overlay().For("whisper-tiny", "whisper-tiny.q5-1"), "0.4.2-alpha", null, DateTimeOffset.UnixEpoch);

        Assert.Equal("whisper-tiny.q5-1", manifest.Id);
        Assert.Equal("q5-1-whispercpp", manifest.Provenance!.CatalogVariant);
        Assert.Equal([PackageTasks.Transcription], manifest.Model!.Tasks);
        Assert.Equal("OpenAI", manifest.Publisher?.Name);
        Assert.Equal("US", manifest.Publisher?.CountryOfOrigin);
        Assert.Equal("mit", manifest.License?.Spdx);
        Assert.True(manifest.License?.CommercialUse);
        Assert.Equal(">=0.4.0", manifest.Requirements!.Engine);
        Assert.Equal(variant.Revision, manifest.Provenance!.Sources[0].Revision);
        Assert.Equal(variant.Files[0].Sha256, manifest.Provenance.Sources[0].Files[0].Sha256);
        var dependency = Assert.Single(manifest.Dependencies);
        Assert.Equal("silero-vad-v5.f32", dependency.Id);
        Assert.True(dependency.IsRequired);
        Assert.Equal("verified", manifest.Verification!.Level);
        Assert.Equal(PackageSpeedRatings.VeryFast, manifest.Ratings?.Speed);
        Assert.NotNull(manifest.Ratings?.Quality);

        // The manifest round-trips through the feed reader.
        var parsed = FeedJson.ReadManifest(FeedJson.Write(manifest));
        Assert.Equal(manifest.Id, parsed.Id);
        Assert.Equal(manifest.Ratings, parsed.Ratings);
    }

    [Fact]
    public void Manifest_PlacesTheVariantInItsModelGroup()
    {
        var entry = Catalog().Entries.Single(candidate => candidate.Id == "qwen3.8-27b");
        var variant = entry.Variants.Single(candidate => candidate.Id == "ud-iq3-xxs-gguf");
        var plan = new FeedDefinition
        {
            Models = [new FeedModelDefinition { Id = "qwen3.8-27b", Entry = "qwen3.8-27b", Variants = [new FeedVariantDefinition { Id = "ud-iq3-xxs", Source = "ud-iq3-xxs-gguf" }, new FeedVariantDefinition { Id = "q4-k-m", Source = "q4-k-m-gguf", Recommended = true }] }],
        }.Plans(Catalog())[0];
        var file = new PackageFile { Name = "qwen3.8-27b.ud-iq3-xxs.1.0.0.slm", Role = PackageFileRoles.Package, Size = 17_000_000_000, Sha256 = new string('a', 64) };
        var context = new PackageContextMemory(65_536, 150_000_000, 4096, 418_435_456, 262_144, 17_329_717_248, 900_000_000);
        var inspection = new CatalogPackageInspection("Qwen3.8 27B", "text-generation", "qwen3_5", 262_144, 27_000_000_000, 16_500_000_000, 3, true)
        {
            WeightTypes = [KeyValuePair.Create("q4_k", 12_000_000_000L), KeyValuePair.Create("q6_k", 4_400_000_000L), KeyValuePair.Create("f32", 100_000_000L), KeyValuePair.Create("i32", 10L)],
            Context = context,
        };
        var manifest = ManifestFactory.Create(plan, inspection, file, "1.0.0", null, "0.4.2-alpha", null, DateTimeOffset.UnixEpoch);

        var group = manifest.Group!;
        Assert.Equal("qwen3.8-27b", group.Id);
        Assert.Equal("ud-iq3-xxs", group.Variant);
        Assert.Equal($"{group.Id}.{group.Variant}", manifest.Id);
        Assert.Equal("UD-IQ3_XXS", group.Quantization);
        Assert.Equal("gguf", group.Format);
        Assert.Equal("reduced", group.Quality);
        Assert.Equal("BF16", group.Reference);
        Assert.Equal(4.89, group.BitsPerWeight);
        Assert.False(group.Recommended);
        Assert.Equal(file.Size, group.Size);
        Assert.Equal(variant.TotalBytes, group.SourceSize);
        Assert.Equal("partial", manifest.Verification!.Level);
        Assert.StartsWith(variant.Verification!, manifest.Verification.Summary, StringComparison.Ordinal);

        Assert.Equal(["q4_k", "q6_k", "f32"], manifest.Requirements!.Kernels.Select(kernel => kernel.WeightType));
        Assert.All(manifest.Requirements.Kernels, kernel => Assert.True(kernel.Fallback));
        var gpu = manifest.Requirements.Memory.Single(memory => memory.Device == "gpu");
        Assert.Equal(16_500_000_000, gpu.Weights);
        Assert.Equal(65_536, gpu.KvBytesPerToken);
        Assert.Equal(150_000_000, gpu.StateBytesPerSlot);
        Assert.Equal(4096, gpu.PerSlotContext!.Tokens);
        Assert.Equal(262_144, gpu.PerSlotContextMax!.Tokens);
        Assert.True(gpu.Overhead >= context.ActivationBytes);
        Assert.Equal(gpu.Weights + gpu.Overhead + (2 * (150_000_000 + (65_536L * 32_768))), gpu.TotalFor(2, 32_768));
    }

    [Fact]
    public void Manifest_OfAQuantizedVariant_NamesTheMix_AndIsSizedFromItself()
    {
        var plan = Plan("gemma4-e4b.q4-k-m");
        var file = new PackageFile { Name = "gemma4-e4b.q4-k-m.1.0.0.slm", Role = PackageFileRoles.Package, Size = 5_000_000_000, Sha256 = new string('a', 64) };
        var inspection = new CatalogPackageInspection("Gemma 4 E4B", "text-generation", "gemma4", 131_072, 8_000_000_000, 4_900_000_000, 3, true);
        var manifest = ManifestFactory.Create(plan, inspection, file, "1.0.0", Overlay().For(plan.ModelId, plan.PackageId), "0.6.1-alpha", null, DateTimeOffset.UnixEpoch);

        Assert.Equal("gemma4-e4b.q4-k-m", manifest.Id);
        Assert.Equal("gemma4-e4b", manifest.Group!.Id);
        Assert.Equal("q4-k-m", manifest.Group.Variant);
        Assert.Equal("Q4_K_M", manifest.Group.Quantization);
        Assert.Equal("Q4_K_M", manifest.Model!.Quantization);
        Assert.Equal("good", manifest.Group.Quality);
        Assert.Equal("BF16", manifest.Group.Reference);
        Assert.Equal("safetensors", manifest.Group.Format);
        Assert.True(manifest.Group.Recommended);
        Assert.Equal("Q4_K_M", manifest.Provenance!.Converter!.Options["quantize"]);
        Assert.Equal("gemma-4-e4b-it", manifest.Provenance.CatalogEntry);
        // Its #1374 comparison note keeps the source's level (Manifest_OfAComparedQuantizedVariant_* covers both cases).
        Assert.NotNull(plan.Verified);
        Assert.Equal("verified", manifest.Verification!.Level);
        Assert.StartsWith("Quantized by Sharplight to Q4_K_M", manifest.Verification.Summary, StringComparison.Ordinal);
        // Without a decoder context the catalog's estimate of the BF16 source does not size the 4-bit package.
        Assert.Empty(manifest.Requirements!.Memory);
        Assert.Equal(48, manifest.Ratings?.Quality);
    }

    [Fact]
    public void Manifest_ListsTheRoutedExpertsOfAMixtureOfExpertsModel()
    {
        var plan = Plan("qwen3.6-35b-a3b.q4-k-m");
        var file = new PackageFile { Name = "moe.slm", Role = PackageFileRoles.Package, Size = 17_000_000_000, Sha256 = new string('a', 64) };
        var inspection = new CatalogPackageInspection("MoE", "text-generation", "qwen3moe", 32_768, 30_000_000_000, 16_500_000_000, 3, true)
        {
            Context = new PackageContextMemory(65_536, 0, 4096, 268_435_456, 32_768, 2_147_483_648, 900_000_000),
            Experts = new PackageExpertMemory(15_000_000_000, 450_000_000),
        };

        var manifest = ManifestFactory.Create(plan, inspection, file, "1.0.0", null, "0.4.2-alpha", null, DateTimeOffset.UnixEpoch);

        Assert.All(manifest.Requirements!.Memory, memory =>
        {
            Assert.Equal(15_000_000_000, memory.ExpertWeights);
            Assert.Equal(450_000_000, memory.ExpertBytesPerToken);
        });
        var bytes = FeedJson.Write(manifest);
        Assert.Contains("\"expertWeights\":15000000000", System.Text.Encoding.UTF8.GetString(bytes).Replace(" ", "", StringComparison.Ordinal), StringComparison.Ordinal);
        var read = FeedJson.ReadManifest(bytes);
        Assert.Equal(450_000_000, read.Requirements!.Memory[0].ExpertBytesPerToken);
    }

    [Fact]
    public void Inspector_CountsOnlyRoutedExpertBanks()
    {
        // Two MoE layers: a routed bank of 8 experts (2 selected per token) for gate and down, and a shared expert (1 of 1, every row
        // runs through it) and a dense projection that do not count.
        const int hidden = 8;
        const int inner = 16;
        const int experts = 8;
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        Value Weight(GraphBuilder builder, string name, params long[] dims)
        {
            var shape = new Shape(dims.Select(dim => (Dim)dim));
            weights[name] = new WeightInfo { Name = name, Type = DataType.F32, Shape = shape, Source = new MemoryWeightSource(new byte[shape.Elements() * sizeof(float)]) };
            return builder.Weight(name);
        }

        var builder = new GraphBuilder("decode", name => weights.GetValueOrDefault(name));
        var tokens = Dim.Sym("T");
        var h = builder.Input("x", InputRole.Other, DataType.F32, new Shape([tokens, hidden]));
        var ids = builder.Input("ids", InputRole.Other, DataType.I32, new Shape([tokens, 2]));
        var shared = builder.Input("shared_ids", InputRole.Other, DataType.I32, new Shape([tokens, 1]));
        for (var layer = 0; layer < 2; layer++)
        {
            h = builder.MatMul(h, Weight(builder, $"dense{layer}", hidden, hidden));
            var up = builder.Emit1("MatMulId", [h, Weight(builder, $"up{layer}", experts, inner, hidden), ids]);
            var down = builder.Emit1("MatMulId", [up, Weight(builder, $"down{layer}", experts, hidden, inner), ids]);
            var sharedUp = builder.Emit1("MatMulId", [h, Weight(builder, $"shared{layer}", 1, inner, hidden), shared]);
            builder.Output($"down{layer}", down);
            builder.Output($"shared{layer}", sharedUp);
        }

        builder.Output("y", h);
        var measured = CatalogPackageInspector.MeasureExperts(builder.Build());

        long bank = (long)experts * inner * hidden * sizeof(float);
        Assert.NotNull(measured);
        Assert.Equal(4 * bank, measured.Bytes);
        Assert.Equal(4 * (bank / experts * 2), measured.BytesPerToken);
    }

    [Fact]
    public void Calibration_CollectsAnImportanceMatrixOnARealPackage()
    {
        // The same package as the inspector test (or any small LLM the loader opens); skipped otherwise. Two short chunks on two CPU threads.
        var path = Environment.GetEnvironmentVariable("SHARPLIGHT_FEED_TEST_PACKAGE");
        if (path is null || !File.Exists(path))
        {
            Assert.Skip("SHARPLIGHT_FEED_TEST_PACKAGE (a built qwen3-0.6b .slm) is not set.");
        }

        var calibration = new FeedCalibration { TextPath = Path.Combine(s_root, FeedToolPaths.CalibrationText), Chunk = 64, MaxChunks = 2, Device = "cpu:0", Threads = 2 };
        using var services = SharplightDefaults.CreateServiceProvider();
        var lines = new List<string>();
        var result = calibration.Collect(services, path, lines.Add, TestContext.Current.CancellationToken);
        Assert.Equal(("wikitext-2-train-600k.txt", 2, 64, "cpu:0"), (result.Text, result.Chunks, result.Chunk, result.Device));
        Assert.Equal(Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(calibration.TextPath))), result.Sha256);
        Assert.Contains(result.Importance.Keys, name => name.StartsWith("layers.0.", StringComparison.Ordinal));
        Assert.All(result.Importance.Keys, name => Assert.StartsWith("layers.", name, StringComparison.Ordinal));
        Assert.All(result.Importance.Values, values => Assert.True(values.Length > 0 && values.All(float.IsFinite) && values.Any(value => value > 0)));
        Assert.Contains(lines, line => line.Contains("chunk 2/2", StringComparison.Ordinal));
    }

    [Fact]
    public void Inspector_SizesTheDecoderStateOfARealPackage()
    {
        // A built package from the local store when present (feedtool build of a Qwen3 0.6B Q8_0 package); skipped otherwise.
        var path = Environment.GetEnvironmentVariable("SHARPLIGHT_FEED_TEST_PACKAGE");
        if (path is null || !File.Exists(path))
        {
            Assert.Skip("SHARPLIGHT_FEED_TEST_PACKAGE (a built qwen3-0.6b .slm) is not set.");
        }

        var inspection = CatalogPackageInspector.Inspect(path);
        var context = inspection.Context!;
        // Qwen3 0.6B: 28 layers x 8 KV heads x 128 x (K + V) x 2 bytes.
        Assert.Equal(28L * 8 * 128 * 2 * 2, context.KvBytesPerToken);
        Assert.Equal(0, context.StateBytesPerSlot);
        Assert.Equal(context.KvBytesPerToken * context.DefaultTokens, context.DefaultBytes);
        Assert.Equal("q8_0", inspection.WeightTypes[0].Key);
    }

    [Fact]
    public void Inspector_MeasuresTheRoutedExpertsOfARealMixtureOfExpertsPackage()
    {
        // OLMoE-1B-7B (converted .slm): 16 layers of 64 routed experts, 8 per token, gate / up / down of 2048 x 1024 each; skipped without the file.
        var path = Environment.GetEnvironmentVariable("SHARPLIGHT_FEED_TEST_MOE_PACKAGE");
        if (path is null || !File.Exists(path))
        {
            Assert.Skip("SHARPLIGHT_FEED_TEST_MOE_PACKAGE (a converted OLMoE-1B-7B .slm) is not set.");
        }

        var inspection = CatalogPackageInspector.Inspect(path);
        var experts = inspection.Experts!;
        TestContext.Current.TestOutputHelper?.WriteLine($"OLMoE: weights {inspection.WeightBytes} B, routed experts {experts.Bytes} B, per token {experts.BytesPerToken} B");

        Assert.Equal(experts.Bytes / 8, experts.BytesPerToken);
        Assert.InRange(experts.Bytes / (double)inspection.WeightBytes, 0.8, 0.95);
        Assert.InRange(experts.Bytes, 3_000_000_000L, 4_000_000_000L);
    }

    [Fact]
    public void QualityTiersAreTheSameInCatalogAndFeed() => Assert.Equal(CatalogQualityTiers.All, PackageQualityTiers.All);

    [Theory]
    [InlineData("qwen3-0.6b", "chat")]
    [InlineData("all-minilm-l6-v2", "embedding")]
    [InlineData("ms-marco-minilm-l6-v2", "rerank")]
    [InlineData("silero-vad-v5", "voice-activity")]
    [InlineData("triposr", "3d-generation")]
    [InlineData("colqwen2-v1.0", "embedding")]
    public void Tasks_FollowKindAndTags(string entryId, string task)
    {
        var entry = Catalog().Entries.Single(candidate => candidate.Id == entryId);
        Assert.Contains(task, CatalogManifestFactory.Describe(entry).Tasks);
    }

    [Theory]
    [InlineData("colpali-v1.3")]
    [InlineData("colqwen2-v1.0")]
    public void VisualRetrieval_EmbedsTextAndImages(string entryId)
    {
        var modalities = CatalogManifestFactory.Describe(Catalog().Entries.Single(candidate => candidate.Id == entryId)).Modalities;
        Assert.Equal(["text", "image"], modalities.Input);
        Assert.Equal(["embedding"], modalities.Output);
    }

    [Fact]
    public void ThreeDGeneration_TakesAnImageAndGivesAMesh()
    {
        var modalities = CatalogManifestFactory.Describe(Catalog().Entries.Single(candidate => candidate.Id == "triposr")).Modalities;
        Assert.Equal(["image"], modalities.Input);
        Assert.Equal(["mesh"], modalities.Output);
    }

    private static ProvenanceSource[] Pins(string revision = "1") => [new() { Repository = "org/model", Revision = new string(revision[0], 40), Role = "primary" }];

    private static PackageManifest Draft(string kind, string sha256, ProvenanceSource[] pins) => new()
    {
        Id = "model.q8",
        Version = "1.0.0",
        Files = [new PackageFile { Name = "pending.slm", Role = PackageFileRoles.Package, Size = 3, Sha256 = sha256 }],
        Model = new PackageModel { Kind = kind, Tasks = [kind] },
        Provenance = new PackageProvenance { Sources = pins, Built = DateTimeOffset.UtcNow, Converter = new ConverterInfo { Engine = "9.9.9", Tool = "feedtool 9.9.9" } },
        Requirements = new PackageRequirements { Engine = ">=9.9.0" },
    };

    private static async Task<(string Feed, FeedSigningKey Key, PackageManifest Published)> PublishedFeedAsync(TempDirectory directory, string kind)
    {
        var feed = directory.Combine("feed");
        Directory.CreateDirectory(feed);
        using var root = FeedSigningKey.Generate();
        var key = FeedSigningKey.Generate();
        FeedPublisher.WriteKeySet(feed, new FeedKeySet { Version = 1, Issued = DateTimeOffset.UtcNow.AddDays(-1), Keys = [new FeedKeySetEntry { KeyId = key.KeyId, PublicKey = key.PublicKey.Base64 }] }, root);
        var staged = directory.Combine("staged");
        Directory.CreateDirectory(staged);
        await File.WriteAllBytesAsync(Path.Combine(staged, "model.q8.1.0.0.slm"), [1, 2, 3], TestContext.Current.CancellationToken);
        var file = await PackageFileHasher.DescribeAsync(Path.Combine(staged, "model.q8.1.0.0.slm"), "model.q8.1.0.0.slm", cancellationToken: TestContext.Current.CancellationToken);
        var manifest = Draft(kind, file.Sha256, Pins()) with { Files = [file] };
        await File.WriteAllBytesAsync(Path.Combine(staged, FeedLayout.ManifestFileName), FeedJson.Write(manifest), TestContext.Current.CancellationToken);
        await new FeedPublisher().PublishAsync(feed, [staged], key, new FeedPublishOptions { Channel = FeedChannels.Unstable }, TestContext.Current.CancellationToken);
        return (feed, key, manifest);
    }

    [Fact]
    public async Task Versions_FollowPinsAndContent()
    {
        using var directory = new TempDirectory();
        Assert.Equal("1.0.0", VersionPlanner.Plan(null, Draft("embeddings", new string('a', 64), Pins()))!.Version);
        var (feed, key, published) = await PublishedFeedAsync(directory, "embeddings");
        using var _ = key;
        var sha = published.PrimaryFile!.Sha256;

        // Identical file and metadata (a rebuild by a newer engine changes only build time, converter and minimum engine): nothing.
        Assert.Null(VersionPlanner.Plan(feed, Draft("embeddings", sha, Pins())));
        // A changed file is a new version as before.
        Assert.Equal("1.1.0", VersionPlanner.Plan(feed, Draft("embeddings", new string('b', 64), Pins()))!.Version);
        Assert.Null(VersionPlanner.Plan(feed, Draft("embeddings", new string('b', 64), Pins()))!.ReusesPayloadOf);
        Assert.Equal("2.0.0", VersionPlanner.Plan(feed, Draft("embeddings", new string('b', 64), Pins("2")))!.Version);
        // A rebuild with other bytes from the same pins (e.g. quantized with an importance matrix now, #1376) is a MINOR version, whatever the
        // converter options say.
        var calibrated = Draft("embeddings", new string('d', 64), Pins());
        calibrated = calibrated with { Provenance = calibrated.Provenance! with { Converter = new ConverterInfo { Engine = "0.6.1", Tool = "feedtool 0.6.1", Options = new Dictionary<string, string> { ["quantize"] = "Q4_K_M", ["imatrix"] = "wikitext-2-train-600k.txt" } } } };
        Assert.Equal("1.1.0", VersionPlanner.Plan(feed, calibrated)!.Version);
    }

    [Fact]
    public async Task ChangedMetadataWithSamePayload_PublishesPatchVersionSharingThePayload()
    {
        using var directory = new TempDirectory();
        var (feed, key, published) = await PublishedFeedAsync(directory, "embeddings");
        using var _ = key;
        var file = published.PrimaryFile!;
        var plan = VersionPlanner.Plan(feed, Draft("reranker", file.Sha256, Pins()))!;
        Assert.Equal("1.0.1", plan.Version);
        Assert.Equal("1.0.0", plan.ReusesPayloadOf!.Version);

        var staged = directory.Combine("staged-1.0.1");
        Directory.CreateDirectory(staged);
        var manifest = Draft("reranker", file.Sha256, Pins()) with { Version = "1.0.1", Files = [file with { Name = "model.q8.1.0.1.slm" }] };
        await File.WriteAllBytesAsync(Path.Combine(staged, FeedLayout.ManifestFileName), FeedJson.Write(manifest), TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(Path.Combine(staged, FeedLayout.PayloadReuseFileName), FeedJson.Write(new PayloadReuse { Version = "1.0.0", File = file.Name }), TestContext.Current.CancellationToken);
        var result = await new FeedPublisher().PublishAsync(feed, [staged], key, new FeedPublishOptions { Channel = FeedChannels.Unstable }, TestContext.Current.CancellationToken);
        Assert.Equal(["model.q8@1.0.1"], result.Added);

        // The new version has its own manifest (new kind), and the same bytes as the first version's file under its own name.
        var stored = FeedJson.ReadManifest(File.ReadAllBytes(Path.Combine(feed, FeedLayout.Manifest("model.q8", "1.0.1"))));
        Assert.Equal("reranker", stored.Model!.Kind);
        Assert.Equal(File.ReadAllBytes(Path.Combine(feed, FeedLayout.VersionFile("model.q8", "1.0.0", file.Name))), File.ReadAllBytes(Path.Combine(feed, FeedLayout.VersionFile("model.q8", "1.0.1", "model.q8.1.0.1.slm"))));
        Assert.Equal("embeddings", FeedJson.ReadManifest(File.ReadAllBytes(Path.Combine(feed, FeedLayout.Manifest("model.q8", "1.0.0")))).Model!.Kind);

        // Promoting the id takes the latest unstable version.
        await new FeedPublisher().PromoteAsync(feed, FeedChannels.Stable, ["model.q8"], FeedChannels.Unstable, key, cancellationToken: TestContext.Current.CancellationToken);
        var stable = FeedJson.Read<Sharplight.ModelFeed.Index.FeedPackageIndex>(File.ReadAllBytes(Path.Combine(feed, FeedLayout.InChannel(FeedChannels.Stable, FeedLayout.PackageIndex("model.q8")))), "index");
        Assert.Equal(["1.0.1"], stable.Versions.Select(version => version.Version));

        // The new latest version now matches: nothing more to build.
        Assert.Null(VersionPlanner.Plan(feed, Draft("reranker", file.Sha256, Pins())));
    }

    [Fact]
    public async Task ReusedPayload_MustMatchTheEarlierFile()
    {
        using var directory = new TempDirectory();
        var (feed, key, published) = await PublishedFeedAsync(directory, "embeddings");
        using var _ = key;
        var staged = directory.Combine("staged-bad");
        Directory.CreateDirectory(staged);
        var manifest = Draft("reranker", new string('c', 64), Pins()) with { Version = "1.0.1", Files = [published.PrimaryFile! with { Name = "model.q8.1.0.1.slm", Sha256 = new string('c', 64) }] };
        await File.WriteAllBytesAsync(Path.Combine(staged, FeedLayout.ManifestFileName), FeedJson.Write(manifest), TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(Path.Combine(staged, FeedLayout.PayloadReuseFileName), FeedJson.Write(new PayloadReuse { Version = "1.0.0", File = published.PrimaryFile!.Name }), TestContext.Current.CancellationToken);
        await Assert.ThrowsAsync<FeedFormatException>(() => new FeedPublisher().PublishAsync(feed, [staged], key, new FeedPublishOptions { Channel = FeedChannels.Unstable }, TestContext.Current.CancellationToken));
    }

    /// <summary>
    /// The per-slot figures of a sliding-window decoder are the single-sequence session's (window-sized rings for the window layers), not the
    /// plain graph's row per position in every cache: tiny random Gemma 4 (<c>gguf/tiny-random-gemma4-vl-f32.gguf</c>, 8-key windows on every
    /// other layer).
    /// </summary>
    [Fact]
    public void Measure_SizesTheSessionsWindowRings()
    {
        string path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "tiny-random-gemma4-vl-f32.gguf");
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        using var model = new Sharplight.Llm.LlmModel(Sharplight.Tasks.TaskModel.Load(TestHost.Loader, new Sharplight.Llm.LlmLoadOptions { ModelPath = path, Devices = [], ContextLength = 1024 }, cancellationToken: TestContext.Current.CancellationToken));
        var decode = model.Definition.Graph(WellKnown.DecodeGraph);
        // A context long enough for the rings of 512-row passes (at the model's own 1,024 positions a ring would hold more than half of it).
        const int Context = 8192;

        var context = CatalogPackageInspector.Measure(decode, Context)!;
        long plainAtMax = Sharplight.Llm.LlmModel.EstimateSessionFootprint(decode, Context, 512, windowKv: false).StateBytes;
        Assert.Equal(Sharplight.Llm.LlmModel.EstimateSessionFootprint(decode, Context, 512).StateBytes, context.MaxBytes);
        Assert.True(context.MaxBytes < plainAtMax, $"session state {context.MaxBytes} against the plain graph's {plainAtMax}");
        // The window layers' rings do not grow with the context: per token only the full layers' caches remain, about half the plain graph's.
        long plainPerToken = plainAtMax / Context;
        Assert.InRange(context.KvBytesPerToken, plainPerToken / 4, (plainPerToken * 3) / 4);
        Assert.Equal(context.MaxBytes, context.StateBytesPerSlot + (context.KvBytesPerToken * Context));
    }
}
