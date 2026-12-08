using Sharplight.CatalogTool;
using Sharplight.FeedTool;
using Sharplight.Hub.Catalog;
using Sharplight.ModelFeed;

namespace Sharplight.Hub.Tests;

/// <summary>The manifest of a catalog variant a host converts itself (#1787) describes the package like the feed tool does.</summary>
public sealed class CatalogManifestFactoryTests
{
    private static readonly string s_root = CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory);

    private static VerifiedCatalog Catalog() => VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(s_root, CatalogPaths.Catalog)));

    [Fact]
    public void Create_MatchesTheFeedToolsManifestOfTheSameVariant()
    {
        var catalog = Catalog();
        var entry = catalog.Entries.Single(candidate => candidate.Id == "qwen3.8-27b");
        var variant = entry.Variants.Single(candidate => candidate.Id == "q4-k-m-gguf");
        var plan = CatalogInstallPlan.For(entry, variant);
        var feedPlan = new FeedDefinition
        {
            Models = [new FeedModelDefinition { Id = entry.Id, Entry = entry.Id, Variants = [new FeedVariantDefinition { Id = "q4-k-m", Source = variant.Id, Recommended = true }] }],
        }.Plans(catalog)[0];
        var file = new PackageFile { Name = "x.slm", Role = PackageFileRoles.Package, Size = 17_000_000_000, Sha256 = new string('a', 64) };
        var inspection = new CatalogPackageInspection("Qwen3.8 27B", "text-generation", "qwen3_5", 262_144, 27_000_000_000, 16_500_000_000, 3, true)
        {
            WeightTypes = [KeyValuePair.Create("q4_k", 12_000_000_000L), KeyValuePair.Create("f32", 100_000_000L), KeyValuePair.Create("i32", 10L)],
            Context = new PackageContextMemory(65_536, 150_000_000, 4096, 418_435_456, 262_144, 17_329_717_248, 900_000_000),
            Experts = new PackageExpertMemory(1_000_000, 10_000),
        };
        var options = new CatalogManifestOptions
        {
            Id = "catalog.qwen3.8-27b.q4-k-m-gguf",
            Version = "2.0.0",
            Packager = new PackagePackager { Name = "Host" },
            Tool = "host",
            EngineVersion = "0.6.1-alpha.12",
            Built = DateTimeOffset.UnixEpoch,
        };

        var manifest = CatalogManifestFactory.Create(plan, inspection, file, options);
        var feed = ManifestFactory.Create(feedPlan, inspection, file, "1.0.0", null, "0.6.1-alpha.12", null, DateTimeOffset.UnixEpoch);

        Assert.Equal(options.Id, manifest.Id);
        Assert.Equal("2.0.0", manifest.Version);
        Assert.Equal("Host", manifest.Packager!.Name);
        Assert.Equal(">=0.6.0", manifest.Requirements!.Engine);
        Assert.Equal("host", manifest.Provenance!.Converter!.Tool);
        Assert.Equal(feed.Requirements!.Memory, manifest.Requirements.Memory);
        Assert.Equal(feed.Requirements.Kernels, manifest.Requirements.Kernels);
        Assert.Equal(["q4_k", "f32"], manifest.Requirements.Kernels.Select(kernel => kernel.WeightType));
        var gpu = manifest.Requirements.Memory.Single(memory => memory.Device == "gpu");
        Assert.Equal(65_536, gpu.KvBytesPerToken);
        Assert.Equal(4096, gpu.PerSlotContext!.Tokens);
        Assert.Equal(1_000_000, gpu.ExpertWeights);
        Assert.Equal(feed.Model!.Tasks, manifest.Model!.Tasks);
        Assert.Equal(feed.Model.Capabilities, manifest.Model.Capabilities);
        Assert.Equal(feed.Model.Modalities!.Input, manifest.Model.Modalities!.Input);
        Assert.Equal(feed.Model.Modalities.Output, manifest.Model.Modalities.Output);
        Assert.Equal("embedded", manifest.Model.Defaults!.ChatTemplate);
        Assert.Equal(feed.License!.Name, manifest.License!.Name);
        Assert.Equal(feed.License.Url, manifest.License.Url);
        Assert.Equal(feed.Verification!.Level, manifest.Verification!.Level);
        Assert.Equal(feed.Verification.Summary, manifest.Verification.Summary);
        Assert.Equal(feed.Provenance!.Sources.Select(source => (source.Repository, source.Revision, source.Role)), manifest.Provenance.Sources.Select(source => (source.Repository, source.Revision, source.Role)));
        Assert.Equal(variant.Id, manifest.Group!.Variant);
        Assert.Equal(feed.Group!.BitsPerWeight, manifest.Group.BitsPerWeight);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(null, true)]
    public void VisionCapability_NeedsTheTowerInThePackage(bool? tower, bool vision)
    {
        // #2080: gemma-4-31b-it has the vision tag, but a package built from its safetensors carries no tower (the HF import drops it).
        var catalog = Catalog();
        var entry = catalog.Entries.Single(candidate => candidate.Id == "gemma-4-31b-it");
        Assert.Contains(PackageCapabilities.Vision, entry.Tags);
        var variant = entry.Variants.First();
        var file = new PackageFile { Name = "x.slm", Role = PackageFileRoles.Package, Size = 1_000, Sha256 = new string('a', 64) };
        var inspection = new CatalogPackageInspection("Gemma 4 31B", "text-generation", "gemma4", 131_072, 31_000_000_000, 18_000_000_000, 3, true) { HasVisionTower = tower };
        var options = new CatalogManifestOptions { Id = "catalog.gemma-4-31b-it", Version = "1.0.0", Packager = new PackagePackager { Name = "Host" }, Tool = "host", Built = DateTimeOffset.UnixEpoch };
        var feedPlan = new FeedDefinition
        {
            Models = [new FeedModelDefinition { Id = "gemma4-31b", Entry = entry.Id, Variants = [new FeedVariantDefinition { Id = "x", Source = variant.Id, Recommended = true }] }],
        }.Plans(catalog)[0];

        foreach (var manifest in new[]
        {
            CatalogManifestFactory.Create(CatalogInstallPlan.For(entry, variant), inspection, file, options),
            ManifestFactory.Create(feedPlan, inspection, file, "1.0.0", null, "0.6.1", null, DateTimeOffset.UnixEpoch),
        })
        {
            Assert.Equal(vision, manifest.Model!.Capabilities.Contains(PackageCapabilities.Vision));
            Assert.Equal(vision, manifest.Model.Modalities!.Input.Contains("image"));
            Assert.Equal(vision, manifest.Display!.Tags.Contains(PackageCapabilities.Vision));
            Assert.Contains(PackageCapabilities.StructuredOutput, manifest.Model.Capabilities);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(null, true)]
    public void AudioCapability_NeedsTheTowerInThePackage(bool? tower, bool audio)
    {
        // #2154: gemma-4-e4b-it's safetensors carry the conformer audio tower; a package without it cannot take recordings. Images stay.
        var catalog = Catalog();
        var entry = catalog.Entries.Single(candidate => candidate.Id == "gemma-4-e4b-it");
        Assert.Contains(PackageCapabilities.Audio, entry.Tags);
        var variant = entry.Variants.First();
        var file = new PackageFile { Name = "x.slm", Role = PackageFileRoles.Package, Size = 1_000, Sha256 = new string('a', 64) };
        var inspection = new CatalogPackageInspection("Gemma 4 E4B", "text-generation", "gemma4", 131_072, 8_000_000_000, 16_000_000_000, 3, true)
        {
            HasVisionTower = true, HasAudioTower = tower,
        };
        var options = new CatalogManifestOptions { Id = "catalog.gemma-4-e4b-it", Version = "1.0.0", Packager = new PackagePackager { Name = "Host" }, Tool = "host", Built = DateTimeOffset.UnixEpoch };
        var manifest = CatalogManifestFactory.Create(CatalogInstallPlan.For(entry, variant), inspection, file, options);
        Assert.Equal(audio, manifest.Model!.Capabilities.Contains(PackageCapabilities.Audio));
        Assert.Equal(audio, manifest.Model.Modalities!.Input.Contains("audio"));
        Assert.Equal(audio, manifest.Display!.Tags.Contains(PackageCapabilities.Audio));
        Assert.Contains(PackageCapabilities.Vision, manifest.Model.Capabilities);
        Assert.Equal(audio ? ["text", "image", "audio"] : ["text", "image"], manifest.Model.Modalities.Input);
    }

    [Fact]
    public void Create_GivesNoEngineRangeForAnUnknownEngine()
    {
        Assert.Null(CatalogManifestFactory.EngineRange(null));
        Assert.Null(CatalogManifestFactory.EngineRange("dev"));
        Assert.Equal(">=1.2.0", CatalogManifestFactory.EngineRange("1.2.3"));
    }
}
