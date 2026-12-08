using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Tests;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Routed experts on disk on a GPU that copies from the expert cache (<see cref="IComputeDevice.StreamsFromExpertCache"/>):
/// the cache's slots imported (or page-locked), refused and copied through staging, laid out again
/// while the device holds them, and next to the next-layer predictions on the CPU fallback.
/// </summary>
public sealed class DiskExpertStreamingTests
{
    private const int Hidden = 64;
    private const int Inner = 128;
    private const int Experts = 96;
    private const int Slots = 2;
    private const int Layers = 3;
    private const int MinRows = 16;
    private const long LayerExperts = 3L * Experts * Inner * Hidden * sizeof(float);

    /// <summary>
    /// <paramref name="layers"/> MoE layers as the importers build them (a dense projection, norm, router, gated experts, the weighted slot sum,
    /// residual) over the weights of <paramref name="file"/>.
    /// </summary>
    private static ComputeGraph BuildGraph(FileWeights file, Dictionary<string, Models.WeightInfo> weights, int layers, out Value x, out long denseBytes)
    {
        var tg = new TG();
        Value Expert(string name, int seed, params long[] dims)
        {
            if (!weights.TryGetValue(name, out var info))
            {
                weights[name] = info = file.AddF32(name, Rnd.F((int)dims.Aggregate(1L, (a, b) => a * b), seed, 0.08f), dims);
            }

            tg.Weights[name] = info;
            return tg.B.Weight(name);
        }

        x = tg.InF("x", TG.T, Hidden);
        var h = x;
        for (int layer = 0; layer < layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.Add(h, tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(Hidden * Hidden, layer, 0.02f), Hidden, Hidden)));
            var normed = tg.B.RmsNorm(h, tg.WF($"norm{layer}", [.. Enumerable.Repeat(1f, Hidden)], Hidden), 1e-6f);
            var logits = tg.B.MatMul(normed, tg.WF($"router{layer}", Rnd.F(Experts * Hidden, 99, 1f), Experts, Hidden));
            var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
            var slotWeights = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
            var gate = tg.B.Emit1("MatMulId", [normed, Expert($"gate{layer}", 10 + layer, Experts, Inner, Hidden), top[1]]);
            var up = tg.B.Emit1("MatMulId", [normed, Expert($"up{layer}", 40 + layer, Experts, Inner, Hidden), top[1]]);
            var act = tg.B.Mul(tg.B.Emit1("Silu", [gate]), up);
            var down = tg.B.Emit1("MatMulId", [act, Expert($"down{layer}", 70 + layer, Experts, Hidden, Inner), top[1]]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeights), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        denseBytes = layers * (Hidden + Experts + 1) * Hidden * (long)sizeof(float);
        return tg.B.Build();
    }

    /// <summary>The dense layers (and one layer's experts streamed in, with <paramref name="stream"/>) on the GPU, every layer's experts on the CPU.</summary>
    private static PlacementOptions Placement(IComputeDevice gpu, long denseBytes, ExpertStore? store, bool stream) => new()
    {
        Devices = [new DeviceSlot { Device = gpu, MemoryLimit = denseBytes + (1280 << 10) + (stream ? LayerExperts + (2 << 20) : 0) }],
        Fallback = new DeviceSlot { Device = Gpu.Cpu },
        Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64, DiskExperts = store },
        DeviceReserveBytes = 0,
        SegmentReserveBytes = 0,
        StreamExpertsMinRows = MinRows,
    };

    private static float[] Run(CompiledModel model, Value x, int rows, int seed)
    {
        var input = Rnd.F(rows * Hidden, seed, 1f);
        model.SetInput(x, MemoryMarshal.AsBytes(input.AsSpan()));
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        model.Run(parameters);
        var y = new float[rows * Hidden];
        model.GetOutput<float>("y", y);
        return y;
    }

    private static void RequireStreaming(IComputeDevice device)
        => Assert.SkipUnless(device.StreamsFromExpertCache, "The device does not copy from the expert cache.");

    /// <summary>
    /// Prefill-sized passes on the GPU from the cache (chunks of 16 of the 96 experts) equal resident streamed experts bit for bit, with the
    /// slots imported and, under a pinned-memory limit that refuses them, through staging; the next-layer predictions run on the CPU fallback
    /// in segments of their own, also for the decode-sized passes between the prefills, whose experts the CPU reads.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PrefillFromTheCacheMatchesResidentExperts(bool imported)
    {
        var options = new DeviceOptions { UseCompilationCache = false };
        if (!imported)
        {
            // Room for the probe of the device's imports, not for a pool.
            options.MemoryLimits.PinnedHostMemory = 256 << 10;
        }

        using var gpu = Gpu.Open(options);
        RequireStreaming(gpu);
        using var file = new FileWeights();
        var weights = new Dictionary<string, Models.WeightInfo>();
        var graph = BuildGraph(file, weights, Layers, out var x, out long denseBytes);
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(4));
        using var resident = CompiledModel.Compile(graph, Placement(gpu, denseBytes, null, stream: true));
        using var disk = CompiledModel.Compile(graph, Placement(gpu, denseBytes, store, stream: true));
        Assert.Equal(Layers, disk.Plan.DiskExpertGroups.Count);
        Assert.Equal(Layers, resident.StreamedSegmentCount);
        Assert.Equal(Layers, disk.StreamedSegmentCount);

        // The prediction nodes: every ExpertPrefetch on the fallback, in a segment that holds no expert product and no layer's own nodes.
        var predictions = disk.Plan.Segments.Where(s => s.Nodes.Any(n => n.Op == StandardOps.ExpertPrefetch)).ToList();
        Assert.Equal(Layers - 1, predictions.Count);
        Assert.All(predictions, s => Assert.Equal(1, s.DeviceSlot));
        Assert.All(predictions, s => Assert.DoesNotContain(s.Nodes, n => n.Op.Name == "MatMulId"));
        Assert.All(predictions, s => Assert.Empty(s.Outputs));

        // 3: decode-sized (the CPU); 20 / 64: streamed (64 selects nearly every expert, the whole-bank copies).
        foreach (int rows in new[] { 20, 3, 64, 64, 1, 40 })
        {
            if (rows >= MinRows)
            {
                Assert.Equal(Run(resident, x, rows, rows), Run(disk, x, rows, rows));
            }
            else
            {
                Run(disk, x, rows, rows);
            }
        }

        // WebGPU imports no host memory: its queue writes copy the slots, pinned or not (#2186).
        bool pins = imported && TestSwitches.Provider != "webgpu";
        Assert.All(weights.Values, w => Assert.Equal(pins, store.IsPinnedFor(gpu, store.Find(w)!)));
        var stats = store.Statistics;
        Assert.True(stats.Misses + stats.ReadAhead > 0);
    }

    /// <summary>
    /// A second compilation registers one more layer's experts, so the store lays its pools out again while the device holds the first ones
    /// imported: prefill passes of both models then copy from the new slots (with CPU prefill, both models read them on the CPU).
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PassesAfterTheCacheIsLaidOutAgainMatch(bool stream)
    {
        using var gpu = Gpu.Open(new DeviceOptions { UseCompilationCache = false });
        RequireStreaming(gpu);
        using var file = new FileWeights();
        var weights = new Dictionary<string, Models.WeightInfo>();
        // Less than two layers' experts (18 MiB), so they stay on disk.
        using var store = new ExpertStore(12L << 20, ExpertReaders.CreateThreads(4)) { PrefillsOnDevices = stream };
        var twoLayers = BuildGraph(file, weights, 2, out var x2, out long dense2);
        using var first = CompiledModel.Compile(twoLayers, Placement(gpu, dense2, store, stream));
        int rows = stream ? 40 : 2;
        Run(first, x2, rows, 1);
        var threeLayers = BuildGraph(file, weights, 3, out var x3, out long dense3);
        using var second = CompiledModel.Compile(threeLayers, Placement(gpu, dense3, store, stream));
        Assert.Equal(3, second.Plan.DiskExpertGroups.Count);
        Assert.Equal(stream ? 3 : 0, second.StreamedSegmentCount);
        Assert.Equal(0, second.SparseSegmentCount);
        using var resident2 = CompiledModel.Compile(twoLayers, Placement(gpu, dense2, null, stream));
        using var resident3 = CompiledModel.Compile(threeLayers, Placement(gpu, dense3, null, stream));
        for (int pass = 0; pass < 4; pass++)
        {
            Check(Run(resident3, x3, rows, pass), Run(second, x3, rows, pass));
            Check(Run(resident2, x2, rows, pass), Run(first, x2, rows, pass));
        }

        void Check(float[] expected, float[] actual)
        {
            if (stream)
            {
                Assert.Equal(expected, actual);
                return;
            }

            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-3f * (1 + Math.Abs(expected[i])), $"[{i}]: {actual[i]} instead of {expected[i]}");
            }
        }
    }
}
