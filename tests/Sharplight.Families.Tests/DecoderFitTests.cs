using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// A batch decoder that does not fit its memory limit gives way instead of being refused (#210): an explicit paged pool keeps its size and the
/// decoder takes fewer rows per step (the window-sized caches of the sliding-window layers hold a step's new rows), a default-sized pool shrinks
/// first. Tiny random Cohere2 MoE (sliding-window layers of 8 keys) on the CPU; the decoders give the tokens of an unconstrained one.
/// </summary>
public class DecoderFitTests
{
    private const string ModelPath = "gguf/tiny-random-cohere2-moe-f32.gguf";
    private const int Context = 256;
    private const int Rows = 512;

    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    [Fact]
    public async Task ExplicitPool_TakesFewerRowsPerStep()
    {
        string path = Path.Combine(Models, ModelPath);
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        var ct = TestContext.Current.CancellationToken;
        using var device = WindowKvParityTests.OpenDevice(gpu: false);
        using var model = Load(path, device);
        const long pool = 2048;
        int[] expected = await Generate(model, model.CreateBatchDecoder(slots: 2, kvCacheTokens: pool), ct);

        var graph = model.Definition.Graph(WellKnown.DecodeGraph);
        long full = model.DecoderNeed(graph, 2, Context, 2, Rows, pool, null, 0);
        long quarter = model.DecoderNeed(graph, 2, Context, 2, Rows / 4, pool, null, 0);
        Assert.True(quarter < model.DecoderNeed(graph, 2, Context, 2, Rows / 2, pool, null, 0), "the window-sized caches do not depend on the rows per step");
        var dec = (MultiSequenceDecoder)model.CreateBatchDecoder(slots: 2, memoryLimit: quarter, kvCacheTokens: pool);
        Assert.Equal(Rows / 4, dec.MaxBatchTokens);
        Assert.Equal(pool / dec.KvBlockSize, dec.KvBlocksTotal);
        Assert.True(dec.KvWindow > 0);
        Assert.Equal(expected, await Generate(model, dec, ct));

        // Nothing fits: the decoder asked for is compiled (and refused by the planner).
        Assert.Throws<InsufficientMemoryException>(() => model.CreateBatchDecoder(slots: 2, memoryLimit: full / 4, kvCacheTokens: pool));
    }

    [Fact]
    public async Task DefaultPool_ShrinksToFit()
    {
        string path = Path.Combine(Models, ModelPath);
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        var ct = TestContext.Current.CancellationToken;
        using var device = WindowKvParityTests.OpenDevice(gpu: false);
        using var model = Load(path, device);
        const int slots = 4;
        int[] expected = await Generate(model, model.CreateBatchDecoder(slots: 2), ct);

        var graph = model.Definition.Graph(WellKnown.DecodeGraph);
        long pool = (long)slots * Context;
        long half = model.DecoderNeed(graph, slots, Context, slots, Rows, pool / 2, null, 0);
        Assert.True(half < model.DecoderNeed(graph, slots, Context, slots, Rows, pool, null, 0));
        var dec = (MultiSequenceDecoder)model.CreateBatchDecoder(slots: slots, memoryLimit: half);
        Assert.Equal(Rows, dec.MaxBatchTokens);
        Assert.Equal(pool / 2 / dec.KvBlockSize, dec.KvBlocksTotal);
        Assert.Equal(expected, await Generate(model, dec, ct));
    }

    [Fact]
    public void WindowSlots_SizeTheWindowPool()
    {
        // A window pool for fewer slots than the decoder has (#366): the fitting estimate, the footprint and the compiled pool agree.
        string path = Path.Combine(Models, ModelPath);
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        using var device = WindowKvParityTests.OpenDevice(gpu: false);
        using var model = Load(path, device);
        const int slots = 4;
        long pool = (long)slots * Context;
        var graph = model.Definition.Graph(WellKnown.DecodeGraph);
        long all = model.DecoderNeed(graph, slots, Context, slots, Rows, pool, null, 0);
        long one = model.DecoderNeed(graph, slots, Context, slots, Rows, pool, null, 0, windowSlots: 1);
        Assert.True(one < all, $"{one} vs {all}");
        Assert.Equal(all - one, model.EstimateFootprint(slots, Context, pool).Total - model.EstimateFootprint(slots, Context, pool, windowSlots: 1).Total);
        using var dec = (MultiSequenceDecoder)model.CreateBatchDecoder(slots: slots, kvCacheTokens: pool, windowSlots: 1);
        Assert.Equal(KvWindowBlocks.PoolBlocks(1, dec.KvBlockSize, dec.KvWindow, 0, dec.MaxBatchTokens), dec.KvWindowBlocksTotal);
        using var everySlot = (MultiSequenceDecoder)model.CreateBatchDecoder(slots: slots, kvCacheTokens: pool);
        Assert.Equal(KvWindowBlocks.PoolBlocks(slots, dec.KvBlockSize, dec.KvWindow, 0, dec.MaxBatchTokens), everySlot.KvWindowBlocksTotal);
    }

    [Fact]
    public void OneSlot_WindowPoolHoldsAKeptWindow()
    {
        // #745: the hosts' one-slot multi-sequence decoder (#714) sizes its window pool for the live window and one kept window, and the
        // footprint counts it.
        string path = Path.Combine(Models, ModelPath);
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        using var device = WindowKvParityTests.OpenDevice(gpu: false);
        using var model = Load(path, device);
        const long pool = 16 * Context;
        var graph = model.Definition.Graph(WellKnown.DecodeGraph);
        using var dec = (MultiSequenceDecoder)model.CreateBatchDecoder(1, Context, null, null, pool, 0, null, false, singleSlotSession: false);
        Assert.True(dec.KvWindow > 0);
        Assert.Equal(KvWindowBlocks.PoolBlocks(2, dec.KvBlockSize, dec.KvWindow, 0, dec.MaxBatchTokens), dec.KvWindowBlocksTotal);
        Assert.Equal(dec.KvWindowBlocksTotal * dec.KvBlockSize,
            MultiSequenceDecoder.WindowCacheRows(graph, 1, dec.MaxBatchTokens, pool / dec.KvBlockSize, margin: 0));
        // A two-slot pool holds as many windows: two live ones, no kept one.
        Assert.Equal(KvWindowBlocks.PoolBlocks(2, dec.KvBlockSize, dec.KvWindow, 0, dec.MaxBatchTokens) * dec.KvBlockSize,
            MultiSequenceDecoder.WindowCacheRows(graph, 2, dec.MaxBatchTokens, 2 * pool / dec.KvBlockSize, margin: 0));
        // The footprint of the hosts' one-slot decoder counts the kept window: more than a slot of a two-slot decoder with a one-window pool.
        long oneSlot = model.EstimateFootprint(1, Context, pool, 0, false, null, null, false, null, singleSlotSession: false).StateBytes;
        long liveOnly = model.EstimateFootprint(2, Context, pool, windowSlots: 1).StateBytes;
        Assert.True(oneSlot > liveOnly, $"{oneSlot} vs {liveOnly}");
    }

    private static LlmModel Load(string path, IComputeDevice device)
        => new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = Context, MaxBatchTokens = Rows }));

    /// <summary>
    /// Greedy tokens of a prompt longer than a quarter of the rows per step (prefilled in several steps by the smaller decoder); the engine
    /// owns (and disposes) the decoder.
    /// </summary>
    private static async Task<int[]> Generate(LlmModel model, IBatchDecoder decoder, CancellationToken ct)
    {
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions { PrefixCache = false });
        var rng = new Random(3);
        int[] prompt = [.. Enumerable.Range(0, 200).Select(_ => rng.Next(10, 1000))];
        var r = await engine.Submit(new GenerationRequest
        {
            PromptTokens = prompt, MaxTokens = 24, StopAtEog = false, Logprobs = true, Sampling = SamplingParams.GreedyDefault,
        }, ct).CompleteAsync(ct);
        Assert.Null(r.Error);
        return [.. r.Logprobs.Select(l => l.TokenId)];
    }
}
