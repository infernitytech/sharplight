using Sharplight.Hub.Catalog;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.ModelFeed;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Hub.Tests;

/// <summary>
/// Manifest memory of multimodal chat models (#2758): an engine serving images / audio loads the media towers beside its decoder and holds their
/// workspace once (<see cref="ChatEngineBuilder.MediaFootprint"/>), and its multimodal decode graph adds the media embedding rows of a prompt pass
/// (<see cref="LlmModel.MediaRowBytes"/>). Manifests without them left Gemma 4 E4B QAT resident 16.6 % and Ministral 3 3B 15.2 % above the manifest
/// memory. The package inspector measures them from the package alone, and the overhead counts them beside the decoder's activations. Tiny checkpoints
/// on the CPU; skipped when the files are absent.
/// </summary>
public sealed class MultimodalManifestMemoryTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    public static TheoryData<string> Cases => new() { "gemma3-vl-tiny", "qwen2.5-omni-tiny" };

    private static (string Path, string? Mmproj) Files(string name) => name switch
    {
        "gemma3-vl-tiny" => (Path.Combine(Home, "models/gguf/tiny-random-gemma3-vl-f32.gguf"), Path.Combine(Home, "models/gguf/mmproj-tiny-random-gemma3-vl-f32.gguf")),
        // Vision encoder and audio tower.
        "qwen2.5-omni-tiny" => (Path.Combine(Home, "models/hf/tiny-random-qwen2_5-omni"), null),
        _ => throw new ArgumentException(name),
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void The_overhead_of_a_multimodal_package_counts_its_media_towers(string name)
    {
        var (path, mmproj) = Files(name);
        Assert.SkipUnless((File.Exists(path) || File.Exists(Path.Combine(path, "model.safetensors"))) && (mmproj is null || File.Exists(mmproj)), $"{name} not available");
        var cpu = TestHost.Providers.Discover().First(x => x.Provider.Name == "cpu").Provider;
        using var device = cpu.OpenDevice(cpu.GetDevices()[0], new DeviceOptions());
        var options = new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }] };
        if (mmproj is not null)
        {
            options.Auxiliary[AuxiliaryRoles.Mmproj] = mmproj;
        }

        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, options, cancellationToken: TestContext.Current.CancellationToken));
        var chat = new ChatModelOptions { RgbImage = true, AudioInput = true };
        Assert.True(ChatEngineBuilder.TakesMedia(model, chat), "the model serves media");
        var towers = ChatEngineBuilder.MediaFootprint(model, chat);
        Assert.True(towers.ActivationBytes > 0);

        using var directory = new TempDirectory();
        var slm = Path.Combine(directory.Path, $"{name}.slm");
        Sharplight.Package.ModelPackage.Save(slm, model.Definition, [], cancellationToken: TestContext.Current.CancellationToken);
        var inspection = CatalogPackageInspector.Inspect(slm, [PackageTasks.Chat]);

        // The inspector sizes the towers as the engine does at its default load options, from the package alone.
        var media = Assert.IsType<PackageMediaMemory>(inspection.Media);
        Assert.Equal(towers.ActivationBytes, media.VisionActivationBytes + media.AudioActivationBytes);
        Assert.Equal(model.MediaRowBytes, media.RowBytes);
        Assert.Equal(name == "qwen2.5-omni-tiny", media.AudioActivationBytes > 0);

        // The overhead counts the towers' workspace once beside the decoder's activations (the weights hold the towers' weights already).
        var context = Assert.IsType<PackageContextMemory>(inspection.Context);
        Assert.True(inspection.WeightBytes >= towers.WeightBytes);
        Assert.All(CatalogManifestFactory.Memory(0, inspection), entry =>
        {
            Assert.True(entry.Overhead >= towers.ActivationBytes + model.MediaRowBytes, $"overhead {entry.Overhead} below the media footprint {towers}");
            Assert.Equal(context.ActivationBytes + media.Bytes + CatalogManifestFactory.RuntimeBytes, entry.Overhead);
        });

        // A host with another image token budget (#2985): the manifest's imageInput scales the overhead to it, at least the vision encoder's own
        // estimate at that budget (the secant to the probe budget), exact at the probe.
        var growth = media.VisionGrowth ?? throw new InvalidOperationException("no per-image-token growth");
        Assert.Equal(LlmModel.VisionTokenBound(model.Definition, null), growth.Tokens);
        var memory = CatalogManifestFactory.Memory(0, inspection)[0];
        var image = Assert.IsType<ImageInputMemory>(memory.ImageInput);
        Assert.Equal(growth.Tokens, image.Tokens);
        Assert.Equal(growth.BytesPerToken, image.BytesPerToken);
        Assert.Equal(memory.Overhead, memory.OverheadForImageTokens(0));
        Assert.Equal(memory.Overhead, memory.OverheadForImageTokens(image.Tokens));
        foreach (int tokens in new[] { 2560, CatalogPackageInspector.ImageTokensProbe })
        {
            long engine = LlmModel.EstimateVisionFootprint(model.Definition, new ImageTokenLimits(null, tokens)).ActivationBytes;
            long bound = LlmModel.VisionTokenBound(model.Definition, new ImageTokenLimits(null, tokens))!.Value;
            long scaled = memory.OverheadForImageTokens(tokens) - (memory.Overhead - media.VisionActivationBytes);
            Assert.InRange(scaled, engine, engine + (bound - image.Tokens));
        }

        // A smaller budget needs less, down to the encoder's smallest bound (a budget above a model's own pixel budget grows it: tiny Gemma 3 counts 4 tokens).
        Assert.True(memory.OverheadForImageTokens(Math.Max(1, image.Tokens / 2)) <= memory.Overhead);
        Assert.Equal(memory.OverheadForImageTokens(Math.Max(1, image.MinTokens)), memory.OverheadForImageTokens(1));

        // The figure survives the manifest's JSON.
        var manifest = new PackageManifest
        {
            Id = name,
            Version = "1.0.0",
            Model = new PackageModel { Kind = ModelKinds.TextGeneration },
            Requirements = new PackageRequirements { Memory = [memory] },
        };
        var read = FeedJson.ReadManifest(FeedJson.Write(manifest)).Requirements!.Memory[0];
        Assert.Equal(image, read.ImageInput);
        Assert.Equal(memory.OverheadForImageTokens(2560), read.OverheadForImageTokens(2560));
    }

    /// <summary>A text-only package has no media figure and keeps the decoder's overhead.</summary>
    [Fact]
    public void A_text_only_package_has_no_media_memory()
    {
        var inspection = new CatalogPackageInspection("tiny", "text-generation", "llama", 4096, 1000, 4000, 3, true)
        {
            Context = new PackageContextMemory(1024, 0, 4096, 4_194_304, 4096, 4_194_304, 10_000_000),
        };
        Assert.Null(inspection.Media);
        Assert.All(CatalogManifestFactory.Memory(0, inspection), entry => Assert.Equal(10_000_000 + CatalogManifestFactory.RuntimeBytes, entry.Overhead));
        var withMedia = inspection with { Media = new PackageMediaMemory(3_000_000, 2_000_000, 500_000) };
        Assert.All(CatalogManifestFactory.Memory(0, withMedia), entry => Assert.Equal(15_500_000 + CatalogManifestFactory.RuntimeBytes, entry.Overhead));
        Assert.All(CatalogManifestFactory.Memory(0, inspection), entry => Assert.Null(entry.ImageInput));
        Assert.All(CatalogManifestFactory.Memory(0, withMedia), entry => Assert.Null(entry.ImageInput));
    }

    /// <summary><see cref="Sharplight.ModelFeed.MemoryRequirement.OverheadForImageTokens(int)"/> (#2985): linear in the budget, floored at the encoder's smallest bound.</summary>
    [Fact]
    public void The_overhead_follows_the_image_token_budget()
    {
        var memory = new Sharplight.ModelFeed.MemoryRequirement
        {
            Device = "gpu",
            Overhead = 1_000_000_000,
            ImageInput = new ImageInputMemory { Tokens = 1024, MinTokens = 256, BytesPerToken = 700_000 },
        };
        Assert.Equal(1_000_000_000, memory.OverheadForImageTokens(0));
        Assert.Equal(1_000_000_000, memory.OverheadForImageTokens(1024));
        Assert.Equal(1_000_000_000 + (1536L * 700_000), memory.OverheadForImageTokens(2560));
        Assert.Equal(1_000_000_000 - (768L * 700_000), memory.OverheadForImageTokens(64));
        Assert.Equal(1_000_000_000, (memory with { ImageInput = null }).OverheadForImageTokens(2560));
    }
}
