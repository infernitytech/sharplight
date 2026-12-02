using System.Diagnostics;
using Sharplight.Import.Gguf;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Hub;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Before downloading (#666): the GGUF bytes the variant probe fetched size the model as the engine sizes the downloaded file
/// (<see cref="IModelRuntime.EstimateHeaderFootprintAsync"/> against <see cref="IModelRuntime.EstimateFootprintAsync"/>).
/// </summary>
public sealed class HeaderFootprintTests : IDisposable
{
    private static readonly string s_gemma = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "models/gguf/gemma-4-12b-qat/gemma-4-12b-it-qat-q4_0.gguf");

    private readonly string _directory = Directory.CreateTempSubdirectory("sharplight-header-footprint-").FullName;

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    [Fact]
    public async Task TheProbedHeader_SizesTheModelAsTheDownloadedFile()
    {
        var ct = TestContext.Current.CancellationToken;
        string path = Path.Combine(_directory, "tiny-llama.gguf");
        File.WriteAllBytes(path, TinyLlama());
        var probe = await VariantProbe.ProbeGgufAsync(new LocalRanges(path).ReadAsync, readWeightFormats: true, ct);
        var header = Assert.Single(probe.Header!);

        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        foreach (var settings in new[]
        {
            new LoadSettings { ContextLength = 512, BatchTokens = 64, Slots = 1 },
            new LoadSettings { ContextLength = 1024, BatchTokens = 128, Slots = 3, KvCacheType = "q8_0" },
        })
        {
            var fromHeader = await runtime.EstimateHeaderFootprintAsync([header], settings, ct);
            var fromFile = await runtime.EstimateFootprintAsync(new ModelLoadRequest("tiny", path, settings, []), ct);
            Assert.Equal(fromFile, fromHeader);
        }

        // A probe without the weight formats reads no tensor table, so it has no header to size.
        var shapeOnly = await VariantProbe.ProbeGgufAsync(new LocalRanges(path).ReadAsync, readWeightFormats: false, ct);
        Assert.Null(shapeOnly.Header);
    }

    [Fact]
    public async Task BytesThatEndWithinTheHeader_GiveNoFootprint()
    {
        var bytes = TinyLlama();
        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        var footprint = await runtime.EstimateHeaderFootprintAsync([bytes.AsMemory(0, 200)], new LoadSettings(), TestContext.Current.CancellationToken);
        Assert.Null(footprint);
    }

    /// <summary>The customer model of #656 (Gemma 4 12B QAT q4_0): the probe's bytes give the file's footprint, and quickly.</summary>
    [Fact]
    public async Task Gemma4_12B_ProbedHeader_SizesTheModelAsTheFile()
    {
        Assert.SkipUnless(File.Exists(s_gemma), "Gemma 4 12B QAT q4_0 not found");
        var ct = TestContext.Current.CancellationToken;
        var ranges = new LocalRanges(s_gemma);
        var probe = await VariantProbe.ProbeGgufAsync(ranges.ReadAsync, readWeightFormats: true, ct);
        var header = probe.Header;
        Assert.NotNull(header);

        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        var settings = new LoadSettings { ContextLength = 8192, BatchTokens = 512, Slots = 1 };
        var timer = Stopwatch.StartNew();
        var fromHeader = await runtime.EstimateHeaderFootprintAsync(header, settings, ct);
        TestContext.Current.SendDiagnosticMessage($"Gemma 4 12B: {ranges.BytesRead >> 20} MiB fetched, header sized in {timer.ElapsedMilliseconds} ms: {fromHeader}");
        var fromFile = await runtime.EstimateFootprintAsync(new ModelLoadRequest("gemma", s_gemma, settings, []), ct);
        Assert.Equal(fromFile, fromHeader);
    }

    /// <summary>A two-layer llama GGUF with f32 zero weights (as Sharplight.Hosting.Tests' header tests write it).</summary>
    private static byte[] TinyLlama()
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
}
