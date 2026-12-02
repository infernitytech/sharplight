using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// Weights larger than a device's largest buffer (Vulkan without sparse binding, #747) are split into row ranges: products concatenate
/// the pieces' columns, lookups pick the piece each id falls in. Both must give the unsplit graph's results bit for bit.
/// </summary>
public class WeightSplittingTests
{
    private const int K = 64;

    private static byte[] Q8Rows(int rows, int k, int seed)
    {
        var rnd = new Random(seed);
        int blocks = rows * k / 32;
        var bytes = new byte[blocks * 34];
        for (int b = 0; b < blocks; b++)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan(b * 34), (Half)(0.01f + 0.02f * (float)rnd.NextDouble()));
            for (int i = 0; i < 32; i++)
            {
                bytes[b * 34 + 2 + i] = (byte)rnd.Next(256);
            }
        }

        return bytes;
    }

    [Theory]
    [InlineData(1000, 100_000)]   // f32 rows of 256 bytes: 390 rows per piece, below the alignment → 3 pieces of 334
    [InlineData(2000, 300_000)]   // 1171 rows fit → 1024 (aligned) → 2 pieces of 1024 / 976
    public void MatMulPiecesConcatenateToTheUnsplitProduct(int n, long limit)
    {
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, K);
        var w = tg.WF("w", Kit.Rand(n * K, 7, 0.1f), n, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var g = tg.B.Build();

        var split = WeightSplitting.Split(g, limit);

        var ranges = WeightSplitting.Ranges(w, limit)!;
        Assert.Equal(ranges.Count, Count(split, "MatMul"));
        Assert.Equal(1, Count(split, "Concat"));
        Assert.All(split.Weights, v => Assert.True(v.Weight!.ByteSize <= limit, $"{v} exceeds the limit"));
        Assert.Equal(w.Weight!.ByteSize, split.Weights.Sum(v => v.Weight!.ByteSize));
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(5 * K, 3)) }, Kit.P(5), Kit.P(1));
    }

    [Fact]
    public void QuantizedMatMulSplitsOnWholeBlocks()
    {
        const int n = 768;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, K);
        var w = tg.W("w", DataType.Q8_0, new Shape(n, K), Q8Rows(n, K, 9));
        tg.B.Output("y", tg.B.MatMul(x, w));
        var g = tg.B.Build();

        long limit = 300 * 68;   // 300 rows of two Q8_0 blocks fit → 256 rows per piece
        var split = WeightSplitting.Split(g, limit);

        Assert.Equal([(0L, 256L), (256L, 256L), (512L, 256L)], WeightSplitting.Ranges(w, limit));
        Assert.Equal(3, Count(split, "MatMul"));
        Assert.All(split.Weights, v => Assert.Equal(DataType.Q8_0, v.Type));
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(4 * K, 5)) }, Kit.P(4));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GatherPicksTheRowsOfEachIdsPiece(bool half)
    {
        const int v = 1000;
        const int d = 16;
        var tg = new TestGraph();
        var ids = tg.In("ids", DataType.I32, TestGraph.T);
        var table = half
            ? tg.W("table", DataType.F16, new Shape(v, d), MemoryMarshal.AsBytes(Kit.Rand(v * d, 4).Select(f => (Half)f).ToArray().AsSpan()).ToArray())
            : tg.WF("table", Kit.Rand(v * d, 4), v, d);
        var attributes = half ? Attributes.From(("out_type", DataType.F16)) : null;
        tg.B.Output("rows", tg.B.Emit1("Gather", [table, ids], attributes));
        var g = tg.B.Build();

        long limit = 300L * d * (half ? 2 : 4);
        var split = WeightSplitting.Split(g, limit);

        int pieces = WeightSplitting.Ranges(table, limit)!.Count;
        Assert.Equal(4, pieces);
        Assert.Equal(pieces, Count(split, "Gather"));
        Assert.Equal(pieces - 1, Count(split, "Where"));
        int[] picked = [0, 999, 249, 250, 251, 499, 500, 750, 749, 1, 998, 333, 666, 2, 500, 0];
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [ids] = Bytes(picked) }, Kit.P(picked.Length));
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [ids] = Bytes([750, 3, 999]) }, Kit.P(3));
    }

    [Fact]
    public void TokenIdBoundSeesThroughTheSplitTable()
    {
        const int v = 1000;
        var tg = new TestGraph();
        var ids = tg.B.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(TestGraph.T));
        var table = tg.WF("embd", Kit.Rand(v * 8, 2), v, 8);
        tg.B.Output("rows", tg.B.Gather(table, ids));
        var g = tg.B.Build();

        var split = WeightSplitting.Split(g, 200 * 8 * 4);

        Assert.True(Count(split, "Gather") > 1);
        Assert.Equal(v, TokenEmbeddingRows.Of(g));
        Assert.Equal(v, TokenEmbeddingRows.Of(split));
    }

    [Fact]
    public void TiedTableAndHeadShareTheirPieces()
    {
        const int v = 1000;
        var tg = new TestGraph();
        var ids = tg.In("ids", DataType.I32, TestGraph.T);
        var table = tg.WF("embd", Kit.Rand(v * K, 6, 0.1f), v, K);
        var h = tg.B.Gather(table, ids);
        tg.B.Output("logits", tg.B.MatMul(h, table));
        var g = tg.B.Build();

        var split = WeightSplitting.Split(g, 400 * K * 4);

        var pieces = split.Weights.ToList();
        Assert.Equal(WeightSplitting.Ranges(table, 400 * K * 4)!.Count, pieces.Count);
        Assert.Equal(pieces.Count, Count(split, "Gather"));
        Assert.Equal(pieces.Count, Count(split, "MatMul"));
        // The same piece instances also for another graph from the same source (one device buffer under SharedWeights).
        var again = WeightSplitting.Split(g, 400 * K * 4);
        Assert.Equal(pieces.Select(p => p.Weight), again.Weights.Select(p => p.Weight));
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [ids] = Bytes([5, 999, 400, 399, 800]) }, Kit.P(5));
    }

    [Fact]
    public void WeightsThatFitOrNoLimitLeaveTheGraphAlone()
    {
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, K);
        var w = tg.WF("w", Kit.Rand(100 * K, 1), 100, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var g = tg.B.Build();

        Assert.Same(g, WeightSplitting.Split(g, long.MaxValue));
        Assert.Same(g, WeightSplitting.Split(g, 100 * K * 4));
        // More than 64 pieces (one row each would be needed): left whole, the allocation fails clearly instead.
        Assert.Same(g, WeightSplitting.Split(g, K * 4));
        Assert.Null(WeightSplitting.Ranges(w, 1));
    }

    [Fact]
    public void PlannerCountsThePiecesOnTheLimitedDevice()
    {
        const int n = 1000;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, K);
        var w = tg.WF("w", Kit.Rand(n * K, 7, 0.1f), n, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var g = tg.B.Build();
        long limit = 100_000;
        var device = new LargestBufferDevice(Kit.Device, limit);
        var placement = new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 8, ContextLength = 8, DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot } },
            ReservePerDevice = 0,
        };

        Assert.Equal(limit, CompiledModel.LargestWeightBuffer(placement));
        using var model = CompiledModel.Compile(g, placement);

        var weights = model.Plan.Segments.SelectMany(s => s.Weights).Distinct().ToList();
        Assert.Equal(WeightSplitting.Ranges(w, limit)!.Count, weights.Count);
        Assert.All(weights, v => Assert.True(v.Weight!.ByteSize <= limit));
        Assert.True(model.Plan.BytesPerSlot[0] >= w.Weight!.ByteSize, "the plan does not count the pieces' bytes");
        var input = Kit.Rand(3 * K, 8);
        Kit.Set(model, model.Graph.Inputs[0], input);
        model.Run(Kit.P(3));
        using var plain = Kit.Compile(g, 8, 8);
        Kit.Set(plain, x, input);
        plain.Run(Kit.P(3));
        Assert.Equal(Kit.Out(plain, "y", Kit.P(3)), Kit.Out(model, "y", Kit.P(3)));
    }

    private static byte[] Raw<T>(T[] data) where T : unmanaged => MemoryMarshal.AsBytes(data.AsSpan()).ToArray();

    private const int Experts = 16;
    private const int Inner = 32;
    private const int Slots = 3;

    /// <summary>One routed MoE layer: gate / up over [Experts, Inner, K], their product, down over [Experts, K, Inner], the weighted slot sum.</summary>
    private static ComputeGraph MoeGraph(out Value x, out Value ids, out Value slotWeights, out Value gate, out Value down)
    {
        var tg = new TestGraph();
        x = tg.InF("x", TestGraph.T, K);
        ids = tg.In("ids", DataType.I32, TestGraph.T, Slots);
        slotWeights = tg.InF("slot_weights", TestGraph.T, Slots);
        using var _ = tg.B.Group("layers.0");
        var h = tg.B.MatMul(x, tg.WF("dense", Kit.Rand(K * K, 1, 0.2f), K, K));
        gate = tg.WF("gate", Kit.Rand(Experts * Inner * K, 11, 0.2f), Experts, Inner, K);
        var up = tg.WF("up", Kit.Rand(Experts * Inner * K, 12, 0.2f), Experts, Inner, K);
        down = tg.WF("down", Kit.Rand(Experts * K * Inner, 13, 0.2f), Experts, K, Inner);
        var g = tg.B.Emit1("MatMulId", [h, gate, ids]);
        var u = tg.B.Emit1("MatMulId", [h, up, ids]);
        var d = tg.B.Emit1("MatMulId", [tg.B.Mul(g, u), down, ids]);
        var weighted = tg.B.Mul(d, tg.B.Reshape(slotWeights, 0, Slots, 1));
        var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(weighted, 0, 2, 1)]);
        tg.B.Output("y", tg.B.Add(h, tg.B.Reshape(summed, 0, K)));
        return tg.B.Build();
    }

    [Fact]
    public void ExpertBankPiecesGiveEachSlotItsExpert()
    {
        var g = MoeGraph(out var x, out var ids, out var slotWeights, out var gate, out _);
        long limit = 5L * Inner * K * 4;   // 5 experts fit → 4 pieces of 4 experts

        var split = WeightSplitting.Split(g, limit);

        Assert.Equal([(0L, 4L), (4L, 4L), (8L, 4L), (12L, 4L)], WeightSplitting.Ranges(gate, limit));
        Assert.Equal(3 * 4, Count(split, "MatMulId"));
        Assert.Equal(3 * 3, Count(split, "Where"));
        // gate, up and down share the pieces' ids (the dual gate / up form needs one ids input) and masks.
        Assert.Equal(3, Count(split, "Sub"));
        Assert.Equal(3, Count(split, "GreaterEqual"));
        Assert.All(split.Weights, v => Assert.True(v.Weight!.ByteSize <= limit, $"{v} exceeds the limit"));
        Assert.All(split.Nodes.Where(n => n.Op.Name == "MatMulId"), n => Assert.True(PlacementPlanner.IsRoutedExpertProduct(n)));
        // Every expert of every piece and the pieces' edges.
        int[] picked = [0, 15, 7, 3, 4, 12, 11, 8, 1, 5, 9, 13, 2, 6, 10, 14, 15, 0];
        var inputs = new Dictionary<Value, byte[]>
        {
            [x] = Bytes(Kit.Rand(6 * K, 3)),
            [ids] = Bytes(picked),
            [slotWeights] = Bytes(Kit.Rand(6 * Slots, 4)),
        };
        AssertSameResults(g, split, inputs, Kit.P(6));
        AssertSameResults(g, split, new Dictionary<Value, byte[]>
        {
            [x] = Bytes(Kit.Rand(K, 5)),
            [ids] = Bytes([12, 3, 7]),
            [slotWeights] = Bytes([0.5f, 0.3f, 0.2f]),
        }, Kit.P(1));
    }

    [Fact]
    public void ExpertBankPiecesStayInTheRoutedExpertGroup()
    {
        var g = MoeGraph(out var x, out var ids, out var slotWeights, out var gate, out _);
        long limit = 5L * Inner * K * 4;
        using var device = new LargestBufferDevice(Kit.Device, limit);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        long dense = K * K * 4;
        var placement = new PlacementOptions
        {
            // Room for the dense weight and the transfers, not for the experts: they go to the fallback.
            Devices = [new DeviceSlot { Device = device, MemoryLimit = dense + 64 * 1024 }],
            Fallback = new DeviceSlot { Device = fallback },
            Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4, DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot } },
            ReservePerDevice = 0,
            ReservePerSegment = 0,
            SplitExperts = true,
        };

        using var model = CompiledModel.Compile(g, placement);

        Assert.Equal(1, model.Plan.GroupDevice["layers.0" + PlacementPlanner.ExpertGroupSuffix]);
        Assert.Equal(0, model.Plan.GroupDevice["layers.0"]);
        var onFallback = model.Plan.Segments.Where(s => s.DeviceSlot == 1).SelectMany(s => s.Nodes).ToList();
        Assert.Equal(12, onFallback.Count(n => n.Op.Name == "MatMulId"));
        Assert.Equal(9, onFallback.Count(n => n.Op.Name == "Where"));
        Assert.DoesNotContain(model.Plan.Segments.Where(s => s.DeviceSlot == 0).SelectMany(s => s.Nodes), n => n.Op.Name == "MatMulId");

        float[] input = Kit.Rand(2 * K, 8);
        int[] rows = [0, 9, 15, 4, 3, 12];
        float[] weights = [0.5f, 0.25f, 0.25f, 0.6f, 0.3f, 0.1f];
        float[] Run(CompiledModel m)
        {
            Kit.Set(m, m.Graph.Inputs.First(v => v.Name == "x"), input);
            Kit.Set(m, m.Graph.Inputs.First(v => v.Name == "ids"), rows);
            Kit.Set(m, m.Graph.Inputs.First(v => v.Name == "slot_weights"), weights);
            m.Run(Kit.P(2));
            return Kit.Out(m, "y", Kit.P(2));
        }

        using var whole = Kit.Compile(g);
        Assert.Equal(Run(whole), Run(model));
    }

    [Fact]
    public void CodebookPiecesConcatenateToTheUnsplitProduct()
    {
        const int n = 512, k = 64, inGroup = 8, size = 256;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, k);
        var rnd = new Random(21);
        var codes = tg.W("codes", DataType.I16, new Shape(n, k / inGroup, 1), Raw(Enumerable.Range(0, n * k / inGroup).Select(_ => (short)rnd.Next(size)).ToArray()));
        var books = tg.W("codebooks", DataType.F16, new Shape(1, size, 1, inGroup), Raw(Kit.Rand(size * inGroup, 22, 0.5f).Select(f => (Half)f).ToArray()));
        var scales = tg.W("scales", DataType.F16, new Shape(n, 1, 1, 1), Raw(Kit.Rand(n, 23, 0.5f).Select(f => (Half)(1 + f)).ToArray()));
        tg.B.Output("y", tg.B.Emit1("CodebookMatMul", [x, codes, books, scales]));
        var g = tg.B.Build();

        long limit = 3000;   // 187 rows of codes (16 bytes) fit → 3 pieces of 171 / 171 / 170
        var split = WeightSplitting.Split(g, limit);

        Assert.Equal(3, Count(split, "CodebookMatMul"));
        Assert.All(split.Nodes.Where(m => m.Op.Name == "CodebookMatMul"), m => Assert.Equal(m.Inputs[1].Shape[0], m.Inputs[3].Shape[0]));
        Assert.Single(split.Weights.Where(v => v.Name == "codebooks"));
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(3 * k, 24)) }, Kit.P(3), Kit.P(1));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ConvolutionPiecesConcatenateTheirChannels(bool bias)
    {
        const int o = 64, c = 8;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, c, 6, 6);
        var w = tg.WF("w", Kit.Rand(o * c * 9, 31, 0.2f), o, c, 3, 3);
        Value[] inputs = bias ? [x, w, tg.WF("b", Kit.Rand(o, 32), o)] : [x, w];
        tg.B.Output("y", tg.B.Emit1("Conv", inputs, Attributes.From(("pads", new long[] { 1, 1, 1, 1 }))));
        var g = tg.B.Build();

        long limit = 5000;   // 17 channels of 288 bytes fit → 4 pieces of 16
        var split = WeightSplitting.Split(g, limit);

        Assert.Equal(4, Count(split, "Conv"));
        Assert.Equal(bias ? 8 : 4, split.Weights.Count());
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(2 * c * 36, 33)) }, Kit.P(2));
    }

    [Fact]
    public void Conv1dPiecesConcatenateTheirChannels()
    {
        const int o = 48, c = 16;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, c);
        tg.B.Output("y", tg.B.Emit1("Conv1d", [x, tg.WF("w", Kit.Rand(o * c * 3, 41, 0.2f), o, c, 3), tg.WF("b", Kit.Rand(o, 42), o)],
            Attributes.From(("pad_left", 2L))));
        var g = tg.B.Build();

        var split = WeightSplitting.Split(g, 20 * c * 3 * 4);

        Assert.Equal(3, Count(split, "Conv1d"));
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(10 * c, 43)) }, Kit.P(10));
    }

    /// <summary>A device that runs as <paramref name="inner"/> and holds weights of at most <paramref name="largest"/> bytes per buffer.</summary>
    private sealed class LargestBufferDevice(IComputeDevice inner, long largest) : IComputeDevice
    {
        public DeviceInfo Info => inner.Info;

        public long AvailableMemory => inner.AvailableMemory;

        public long LargestWeightBuffer => largest;

        public OpSupport Supports(Node node) => inner.Supports(node);

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => inner.Compile(segment, options);

        public void Dispose()
        {
        }
    }
}
