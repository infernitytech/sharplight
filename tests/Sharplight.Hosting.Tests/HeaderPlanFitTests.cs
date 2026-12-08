using Microsoft.Extensions.DependencyInjection;
using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// <see cref="IModelHostManager.PlanFit(HostedModelOptions, CancellationToken)"/> size a GGUF model from its
/// start as from the complete file.
/// </summary>
public sealed class HeaderPlanFitTests : IDisposable
{
    private readonly string _directory = Directory.CreateTempSubdirectory("sharplight-header-").FullName;

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    internal static byte[] TinyLlama()
    {
        const int Vocabulary = 64, Width = 32, Feed = 64;
        string[] tokens = ["<unk>", "<s>", "</s>", .. Enumerable.Range(3, Vocabulary - 3).Select(i => $"t{i}")];
        var writer = new GgufWriter()
            .AddMetadata("general.architecture", "llama")
            .AddMetadata("llama.block_count", 2u)
            .AddMetadata("llama.context_length", 1024u)
            .AddMetadata("llama.embedding_length", (uint)Width)
            .AddMetadata("llama.feed_forward_length", (uint)Feed)
            .AddMetadata("llama.attention.head_count", 2u)
            .AddMetadata("llama.attention.head_count_kv", 2u)
            .AddMetadata("llama.attention.layer_norm_rms_epsilon", 1e-5f)
            .AddMetadata("llama.rope.dimension_count", 16u)
            .AddMetadata("tokenizer.ggml.model", "llama")
            .AddMetadata("tokenizer.ggml.tokens", tokens)
            .AddMetadata("tokenizer.ggml.scores", new float[Vocabulary])
            .AddMetadata("tokenizer.ggml.token_type", Enumerable.Repeat(1, Vocabulary).ToArray())
            .AddMetadata("tokenizer.ggml.bos_token_id", 1u)
            .AddMetadata("tokenizer.ggml.eos_token_id", 2u);
        void Add(string name, params long[] ne) => writer.AddTensorNe(name, DataType.F32, new byte[ne.Aggregate(4L, (a, b) => a * b)], ne);
        Add("token_embd.weight", Width, Vocabulary);
        Add("output.weight", Width, Vocabulary);
        Add("output_norm.weight", Width);
        for (int i = 0; i < 2; i++)
        {
            foreach (string projection in (string[])["q", "k", "v", "output"])
            {
                Add($"blk.{i}.attn_{projection}.weight", Width, Width);
            }

            Add($"blk.{i}.attn_norm.weight", Width);
            Add($"blk.{i}.ffn_norm.weight", Width);
            Add($"blk.{i}.ffn_gate.weight", Width, Feed);
            Add($"blk.{i}.ffn_up.weight", Width, Feed);
            Add($"blk.{i}.ffn_down.weight", Feed, Width);
        }

        using var stream = new MemoryStream();
        writer.Write(stream);
        return stream.ToArray();
    }

    private string Write(string name, ReadOnlySpan<byte> bytes)
    {
        string path = Path.Combine(_directory, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private (string Full, string Start, int HeaderBytes) Files()
    {
        var bytes = TinyLlama();
        string full = Write("full.gguf", bytes);
        using var file = GgufFile.Open(full);
        int header = (int)file.DataOffset;
        return (full, Write("start.gguf", bytes.AsSpan(0, header)), header);
    }

    private static ServiceProvider Services()
    {
        var services = new ServiceCollection();
        services.AddSharplight();
        services.AddSharplightHosting(options =>
        {
            options.ReserveBytes = 0;
            options.Defaults.Device = DeviceSpecifications.Cpu;
        });
        return services.BuildServiceProvider();
    }

    [Fact]
    public void ChatModelPlansFromItsStart()
    {
        var (full, start, _) = Files();
        using var services = Services();
        var manager = services.GetRequiredService<IModelHostManager>();

        var plan = manager.PlanFit(new HostedModelOptions { Name = "m", Path = start, Slots = 2, ContextLength = 256 }, TestContext.Current.CancellationToken);
        var complete = manager.PlanFit(new HostedModelOptions { Name = "m", Path = full, Slots = 2, ContextLength = 256 }, TestContext.Current.CancellationToken);

        Assert.Equal(Fit.FitVerdict.Fits, plan.Verdict);
        Assert.Equal(complete.Footprint, plan.Footprint);
        Assert.True(plan.Footprint.WeightBytes > new FileInfo(start).Length);
        Assert.True(plan.Footprint.StateBytes > 0);
        Assert.False(manager.Host.Contains("m"));

        var longer = manager.PlanFit(new HostedModelOptions { Name = "m", Path = start, Slots = 2, ContextLength = 512 }, TestContext.Current.CancellationToken);
        Assert.True(longer.Footprint.StateBytes > plan.Footprint.StateBytes);
    }

    [Fact]
    public void OtherKindsAreSizedByTheirWeights()
    {
        var (full, start, _) = Files();
        using var services = Services();
        var manager = services.GetRequiredService<IModelHostManager>();
        Runtime.ModelFootprint Plan(string path)
            => manager.PlanFit(new HostedModelOptions { Name = "e", Path = path, Kind = HostedModelKind.Embedding }, TestContext.Current.CancellationToken).Footprint;

        Assert.Equal(Plan(full), Plan(start));
        Assert.True(Plan(start).WeightBytes > new FileInfo(start).Length);
    }

    [Fact]
    public void BytesOfARangeRequestSizeLikeTheFile()
    {
        var (full, _, header) = Files();
        using var services = Services();
        var loader = services.GetRequiredService<ModelLoader>();
        var options = new LlmLoadOptions { Devices = [], ContextLength = 256 };
        var bytes = TinyLlama();

        options.ModelPath = full;
        using var complete = new LlmModel(TaskModel.Load(loader, options, cancellationToken: TestContext.Current.CancellationToken));
        using var start = new LlmModel(TaskModel.Load(loader, new ModelSourceSet { Primary = GgufImporter.OpenHeader([bytes.AsMemory(0, header)]) }, options, cancellationToken: TestContext.Current.CancellationToken));

        Assert.Equal(complete.EstimateFootprint(3), start.EstimateFootprint(3));
        Assert.Throws<GgufHeaderOnlyDataException>(() => start.Definition.Weights.Values.First().Source.Read(0, new byte[4]));
    }

    [Theory]
    [InlineData(HostedModelKind.Chat)]
    [InlineData(HostedModelKind.Embedding)]
    public void BytesOfARangeRequestPlanWithTheModelsSettings(HostedModelKind kind)
    {
        var (full, _, header) = Files();
        using var services = Services();
        var manager = services.GetRequiredService<IModelHostManager>();
        HostedModelOptions Options(string? type, int? pool)
            => new() { Name = "m", Path = full, Kind = kind, Slots = 2, ContextLength = 256, KvCacheType = type, KvCacheTokens = pool };
        Fit.FitReport FromBytes(string? type, int? pool) => manager.PlanFit(Options(type, pool),
            new ModelSourceSet { Primary = GgufImporter.OpenHeader([TinyLlama().AsMemory(0, header)]) }, TestContext.Current.CancellationToken);

        foreach (var (type, pool) in ((string?, int?)[])[(null, null), ("f32", null), ("f16", 4096)])
        {
            Assert.Equal(manager.PlanFit(Options(type, pool), TestContext.Current.CancellationToken).Footprint, FromBytes(type, pool).Footprint);
        }

        if (kind == HostedModelKind.Chat)
        {
            Assert.True(FromBytes("f32", null).Footprint.StateBytes > FromBytes("f16", null).Footprint.StateBytes);
            // The sequential engine plans one session of the context length: the KV pool size (KvCacheTokens) is the batching engine's (#1946).
            Assert.Equal(FromBytes("f16", 4096).Footprint.StateBytes, FromBytes("f16", 8192).Footprint.StateBytes);
        }
    }

    [Fact]
    public void AStartThatEndsInTheHeaderSaysSo()
    {
        var (full, _, header) = Files();
        string cut = Write("cut.gguf", TinyLlama().AsSpan(0, header / 2));
        using var services = Services();
        var manager = services.GetRequiredService<IModelHostManager>();

        var error = Assert.Throws<InvalidDataException>(
            () => manager.PlanFit(new HostedModelOptions { Name = "m", Path = cut }, TestContext.Current.CancellationToken));
        Assert.Contains("read more of the file", error.Message, StringComparison.Ordinal);
        // A partial file still does not load.
        Assert.Throws<InvalidDataException>(() => GgufFile.Open(cut));
        Assert.NotNull(full);
    }
}
