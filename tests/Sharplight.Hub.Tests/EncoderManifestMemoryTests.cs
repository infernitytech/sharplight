using Sharplight.Hub.Catalog;
using Sharplight.ModelFeed;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Hub.Tests;

/// <summary>
/// Manifest memory of text embedders and rerankers (#2722): the engine compiles their packed graph for the batch tokens or the model's longest input
/// when longer (#2707), so the manifest's <c>overhead</c> counts a pass of the longest input and <c>longestInput</c> its growth per token, which
/// <see cref="MemoryRequirement.OverheadFor(int)"/> scales down for a shorter chosen longest input.
/// </summary>
public sealed class EncoderManifestMemoryTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf");
    private static readonly string TinyDecoderEmbedder = Path.Combine(Models, "tiny-random-llama-embed-f32.gguf");
    private static readonly string Qwen3Embedding = Path.Combine(Models, "Qwen3-Embedding-0.6B", "Qwen3-Embedding-0.6B-Q8_0.gguf");

    // Builds the model's definition through the engine's architectures (weights stay mapped until the definition's resources are released).
    private static T WithDefinition<T>(string gguf, Func<ModelDefinition, T> use)
    {
        var definition = TestHost.Loader.Build(TestHost.Loader.Open(gguf));
        try
        {
            return use(definition);
        }
        finally
        {
            foreach (var resource in definition.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    /// <summary>
    /// The tiny decoder embedder (llama-embed, context 256) built into a package: the inspector measures its <c>embed</c> graph; with the kind's 8,192
    /// batch tokens its whole context fits a batch pass, so the overhead is that pass plus the runtime and there is no per-token growth.
    /// </summary>
    [Fact]
    public void A_built_embedder_package_lists_its_pass_activations_as_overhead()
    {
        Assert.SkipUnless(File.Exists(TinyDecoderEmbedder), $"Model not found: {TinyDecoderEmbedder}");
        using var directory = new TempDirectory();
        var slm = Path.Combine(directory.Path, "tiny-embed.slm");
        WithDefinition(TinyDecoderEmbedder, definition =>
        {
            Sharplight.Package.ModelPackage.Save(slm, definition, [], cancellationToken: TestContext.Current.CancellationToken);
            return 0;
        });

        // The package names no kind: the task tells the inspector it is an embedder.
        Assert.Null(CatalogPackageInspector.Inspect(slm).Encoder);
        var inspection = CatalogPackageInspector.Inspect(slm, [PackageTasks.Embedding]);
        Assert.Null(inspection.Context);
        var encoder = Assert.IsType<PackageEncoderMemory>(inspection.Encoder);
        Assert.Equal(256, encoder.MaxTokens);
        Assert.Equal(8192, encoder.BatchTokens);
        Assert.True(encoder.MaxActivationBytes > 0);
        Assert.Equal(encoder.BatchActivationBytes, encoder.MaxActivationBytes);
        Assert.Equal(0, encoder.BytesPerToken);

        var memory = CatalogManifestFactory.Memory(0, inspection);
        Assert.Equal(["gpu", "cpu"], memory.Select(entry => entry.Device));
        Assert.All(memory, entry =>
        {
            Assert.Equal(inspection.WeightBytes, entry.Weights);
            Assert.Equal(encoder.MaxActivationBytes + CatalogManifestFactory.RuntimeBytes, entry.Overhead);
            Assert.Null(entry.LongestInput);
            Assert.Null(entry.KvBytesPerToken);
            Assert.Equal(entry.Overhead, entry.OverheadFor(100));
        });
    }

    /// <summary>
    /// With 32 batch tokens the tiny embedder's 256-token context runs in a pass of its own: the activations grow with the longest input, the
    /// manifest's overhead counts the 256-row pass and <see cref="MemoryRequirement.OverheadFor(int)"/> gives the 32-row pass's for a short input.
    /// </summary>
    [Fact]
    public void The_overhead_grows_with_the_longest_input_beyond_the_batch_tokens()
    {
        Assert.SkipUnless(File.Exists(TinyDecoderEmbedder), $"Model not found: {TinyDecoderEmbedder}");
        var options = TaskLoadOptions.ForKind(ModelKinds.TextEmbedding);
        options.MaxBatchTokens = 32;
        var encoder = WithDefinition(TinyDecoderEmbedder, definition => CatalogPackageInspector.MeasureEncoder(definition, ModelKinds.TextEmbedding, options));
        Assert.NotNull(encoder);
        Assert.Equal(32, encoder.BatchTokens);
        Assert.Equal(256, encoder.MaxTokens);
        Assert.True(encoder.MaxActivationBytes > encoder.BatchActivationBytes, $"{encoder.MaxActivationBytes} vs {encoder.BatchActivationBytes}");
        Assert.True(encoder.BytesPerToken > 0);

        var inspection = new CatalogPackageInspection("tiny", ModelKinds.TextEmbedding, "llama", 256, 1000, 4000, 3, false) { Encoder = encoder };
        var memory = CatalogManifestFactory.Memory(0, inspection)[0];
        var input = Assert.IsType<InputActivationMemory>(memory.LongestInput);
        Assert.Equal(256, input.Tokens);
        Assert.Equal(32, input.BatchTokens);
        Assert.Equal(encoder.MaxActivationBytes + CatalogManifestFactory.RuntimeBytes, memory.Overhead);
        Assert.Equal(memory.Overhead, memory.OverheadFor(0));
        Assert.Equal(memory.Overhead, memory.OverheadFor(1000));
        long atBatch = memory.OverheadFor(32);
        Assert.Equal(atBatch, memory.OverheadFor(8));
        Assert.InRange(atBatch, encoder.BatchActivationBytes + CatalogManifestFactory.RuntimeBytes - 224, encoder.BatchActivationBytes + CatalogManifestFactory.RuntimeBytes);
        long half = memory.OverheadFor(144);
        Assert.True(half > atBatch && half < memory.Overhead, $"{atBatch} < {half} < {memory.Overhead}");

        // The figure survives the manifest's JSON.
        var manifest = new PackageManifest
        {
            Id = "tiny-embed",
            Version = "1.0.0",
            Model = new PackageModel { Kind = ModelKinds.TextEmbedding },
            Requirements = new PackageRequirements { Memory = [memory] },
        };
        var read = FeedJson.ReadManifest(FeedJson.Write(manifest)).Requirements!.Memory[0];
        Assert.Equal(input, read.LongestInput);
        Assert.Equal(half, read.OverheadFor(144));
    }

    /// <summary>
    /// Qwen3-Embedding-0.6B (32,768 tokens): the overhead counts a 32,768-row pass, ~2.2 GiB of activations against ~0.8 GiB at the 8,192 batch tokens
    /// (#2707's hosting estimate), and an 8,192-token longest input comes back to the batch pass.
    /// </summary>
    [Fact]
    public void Qwen3_Embedding_counts_a_pass_of_its_32K_input()
    {
        Assert.SkipUnless(File.Exists(Qwen3Embedding), $"Model not found: {Qwen3Embedding}");
        var encoder = WithDefinition(Qwen3Embedding, definition => CatalogPackageInspector.MeasureEncoder(definition, ModelKinds.TextEmbedding));
        Assert.NotNull(encoder);
        Assert.Equal(32_768, encoder.MaxTokens);
        Assert.Equal(8192, encoder.BatchTokens);
        const long MiB = 1L << 20;
        Assert.InRange(encoder.MaxActivationBytes, 1500 * MiB, 3000 * MiB);
        Assert.InRange(encoder.BatchActivationBytes, 400 * MiB, 1100 * MiB);

        var inspection = new CatalogPackageInspection("Qwen3-Embedding-0.6B", ModelKinds.TextEmbedding, "qwen3", 32_768, 600_000_000, 640_000_000, 3, false) { Encoder = encoder };
        var memory = CatalogManifestFactory.Memory(1_500_000_000, inspection)[0];
        Assert.Equal(encoder.MaxActivationBytes + CatalogManifestFactory.RuntimeBytes, memory.Overhead);
        Assert.InRange(memory.OverheadFor(8192) - CatalogManifestFactory.RuntimeBytes, encoder.BatchActivationBytes, encoder.BatchActivationBytes + 24_576);
        TestContext.Current.TestOutputHelper?.WriteLine($"activations: {encoder.BatchActivationBytes / MiB} MiB at 8,192 rows, {encoder.MaxActivationBytes / MiB} MiB at 32,768; {encoder.BytesPerToken} bytes per token");
    }
}
