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
