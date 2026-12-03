using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Shape buckets only where they pay (#651, <see cref="EngineOptions.PricedStepShapes"/>): the price of pad rows against the recording of a
/// new step shape on synthetic step times, and a few new prompt rows after a prefix-cache hit through the engine on a real model (the CPU
/// records no step shapes, so it never pads; on the GPU the unpriced engine pads them to 64 rows).
/// </summary>
[Collection("RealModel")]
public class StepShapePriceTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");
    private static readonly SegmentRunTimings Replayed = new(0, 0, 0, 0, false, true);

    [Fact]
    public void NothingIsPaddedBeforeBothPricesAreMeasured()
    {
        var price = new StepShapePrice();
        Assert.False(price.Pays(1));
        for (int i = 0; i < 40; i++)
        {
            price.Observe(1 + i % 8 * 32, 10 + 0.01 * (i % 8 * 32), Replayed);
        }

        // Rows are priced, but no recording was seen yet.
        Assert.False(price.Priced);
        Assert.False(price.Pays(1));
    }

    [Fact]
    public void CheapRowsPad_ExpensiveRowsDoNot()
    {
        // A GPU whose rows cost 0.02 ms next to a 5 ms recording (the 64-row GEMM tiles of §114): 63 pad rows (1.3 ms) pay.
        var gpu = Observed(fixedMs: 20, rowMs: 0.02, recordMs: 5);
        Assert.True(gpu.Priced);
        Assert.True(gpu.Pays(63));

        // A slow GPU at ~60 prompt tokens per second (#651): 60 pad rows cost about a second against a 3 ms recording.
        var slow = Observed(fixedMs: 60, rowMs: 16, recordMs: 3);
        Assert.True(slow.Priced);
        Assert.False(slow.Pays(60));
        Assert.False(slow.Pays(1));
        Assert.InRange(slow.RowMs, 14, 18);
    }

    [Fact]
    public void FirstRunsCountWithoutTheirRecording()
    {
        // Every prompt step of a slow device records a new shape: their recording is taken out, so the row price is still measured
        // from them (were they left out as outliers, only the decode steps' single row count would remain).
        var price = new StepShapePrice();
        var recorded = new SegmentRunTimings(0, 3, 0, 0, true, false);
        for (int i = 0; i < 40; i++)
        {
            bool prompt = i % 10 == 0;
            int rows = prompt ? 40 + i : 1;
            price.Observe(rows, 60 + 16 * rows + (prompt ? 3 : 0), prompt ? recorded : Replayed);
        }

        Assert.InRange(price.RowMs, 14, 18);
        Assert.Equal(3, price.RecordMs, 6);
        Assert.False(price.Pays(60));
    }

    /// <summary>The CPU and the GPU (Vulkan, or CUDA with <c>SHARPLIGHT_TEST_PROVIDER=cuda</c>); skipped when the model or the GPU is missing.</summary>
    public static TheoryData<bool, bool> Cases() => new()
    {
        { false, true },
        { true, false },
        { true, true },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task FewNewPromptRowsAfterAPrefixHit(bool gpu, bool priced)
    {
        string path = Path.Combine(Models, "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf");
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        using var device = OpenDevice(gpu);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 256 }, cancellationToken: TestContext.Current.CancellationToken));
        var decoder = (MultiSequenceDecoder)model.CreateBatchDecoder(slots: 2);
        Assert.Equal(gpu, decoder.RecordsStepShapes);
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions { PricedStepShapes = priced });
        var rng = new Random(5);
        int[] prompt = [.. Enumerable.Range(0, 150).Select(_ => rng.Next(100, 5000))];
        var ct = TestContext.Current.CancellationToken;
        // Warm-up: the prompt and enough decode steps for the step prices.
        await engine.Submit(new GenerationRequest { PromptTokens = prompt, MaxTokens = 32, Sampling = SamplingOptions.Greedy }, TestContext.Current.CancellationToken).CompleteAsync(ct);
        var lines = new List<string>();
        long padded = 0;
        foreach (int extra in new[] { 4, 9, 30 })
        {
            long before = decoder.PadRowsRun;
            int[] longer = [.. prompt, .. Enumerable.Range(0, extra).Select(_ => rng.Next(100, 5000))];
            var r = await engine.Submit(new GenerationRequest { PromptTokens = longer, MaxTokens = 2, Sampling = SamplingOptions.Greedy }, TestContext.Current.CancellationToken).CompleteAsync(ct);
            long pad = decoder.PadRowsRun - before;
            padded += pad;
            lines.Add($"+{extra} tokens ({r.Usage.CachedTokens} cached): {pad} pad rows");
        }

        var p = engine.GetType().GetField("_shapePrice", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(engine) as StepShapePrice;
        TestContext.Current.SendDiagnosticMessage($"{device.Info.Name} priced={priced}: {string.Join("; ", lines)}; row {p?.RowMs:F4} ms, recording {p?.RecordMs:F2} ms");
        if (!gpu)
        {
            Assert.Equal(0, padded);   // nothing to reuse on a device that records no step shapes
        }
        else if (!priced)
        {
            Assert.True(padded > 0, "the unpriced engine pads a few new prompt rows to a 64-row bucket");
        }
        else
        {
            Assert.NotNull(p);
            Assert.True(p!.Priced);
        }
    }

    private static StepShapePrice Observed(double fixedMs, double rowMs, double recordMs)
    {
        var price = new StepShapePrice();
        var recorded = new SegmentRunTimings(0, recordMs, 0, 0, true, false);
        for (int i = 0; i < 40; i++)
        {
            int rows = 1 + i % 8 * 32;
            bool first = i % 5 == 0;
            price.Observe(rows, fixedMs + rowMs * rows + (first ? recordMs : 0), first ? recorded : Replayed);
        }

        return price;
    }

    private static IComputeDevice OpenDevice(bool gpu)
    {
        if (!gpu)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        IExecutionProvider p = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == CudaProvider.ProviderName
            ? new CudaProvider()
            : new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, $"{p.Name} is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, $"no {p.Name} device");
        return p.OpenDevice(dev!);
    }
}
