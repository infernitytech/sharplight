using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// Weights larger than a device's largest buffer (Vulkan without sparse binding, #747) are split into row ranges: products concatenate
/// the pieces' columns, lookups pick the piece each id falls in. Both must give the unsplit graph's results bit for bit.
/// Split expert banks change how many items each expert's MatMulId gets (other pieces' ids are clamped into range and dropped), so
/// they stay exact only while paired-row kernels sum each row like their single-row form (`Simd.Dot4x2` = two `Dot4`s, #916).
/// A last-bit difference here (#829: AVX-512 / NEON runners) is a kernel that breaks that rule: fix it, don't add a tolerance.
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

    public static TheoryData<string, long> SplitKinds => new()
    {
        { "rows", 300_000 },            // MatMul [2000, 64] f32 by rows
        { "table", 400 * K * 4 },       // tied table and head: Gather and MatMul share the pieces
        { "expert-rows", 5L * 32 * K * 4 },   // MoE banks by rows of every expert (#768)
        { "expert-ranges", 4L * 2 * K * 4 },  // gate / up by expert ranges (#758), down by rows of every expert
        { "nested", 4096 },             // a bank [4, 512, 64] by rows of every expert, each piece again (two passes)
    };

    [Theory]
    [MemberData(nameof(SplitKinds))]
    public void AnotherCopyOfTheModelResolvesEveryPieceByName(string kind, long limit)
    {
        // A segment worker reads the coordinator's split weights by name (#1529): another copy of the model (same data, other sources)
        // resolves every piece to a weight of the same name, type, shape and bytes, and reads a segment of the split graph.
        var g = SplitKindGraph(kind);
        var copy = SplitKindGraph(kind).Weights.Select(v => v.Weight!).ToDictionary(w => w.Name, StringComparer.Ordinal);
        WeightInfo? Lookup(string name) => copy.GetValueOrDefault(name) ?? WeightSplitting.Resolve(name, Lookup);

        var split = WeightSplitting.Split(g, limit);

        var pieces = split.Weights.Select(v => v.Weight!).Where(w => !copy.ContainsKey(w.Name)).ToList();
        Assert.NotEmpty(pieces);
        Assert.All(pieces, piece =>
        {
            var resolved = Lookup(piece.Name);
            Assert.NotNull(resolved);
            Assert.Equal(piece.Name, resolved.Name);
            Assert.Equal(piece.Type, resolved.Type);
            Assert.Equal(piece.Shape, resolved.Shape);
            Assert.NotSame(piece.Source, resolved.Source);
            using var expected = piece.ReadPooled();
            using var actual = resolved.ReadPooled();
            Assert.Equal(expected.ToArray(), actual.ToArray());
        });

        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            SegmentCodec.Write(writer, new GraphSegment
            {
                Graph = split, Index = 0, Nodes = split.Nodes, Inputs = split.Inputs, Outputs = [.. split.Outputs.Values], DeviceSlot = 0,
            });
        }

        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        var read = SegmentCodec.Read(reader, Lookup, out _);
        Assert.Equal(split.Weights.Select(v => v.Weight!.Name), read.Weights.Select(v => v.Weight!.Name));
    }

    [Fact]
    public void NamesThatAreNoPiecesDoNotResolve()
    {
        var w = new TestGraph().WF("w", Kit.Rand(512 * K, 1), 512, K).Weight!;
        var bank = new TestGraph().WF("bank", Kit.Rand(4 * 8 * K, 1), 4, 8, K).Weight!;
        var own = new Dictionary<string, WeightInfo>(StringComparer.Ordinal) { ["w"] = w, ["bank"] = bank };

        Assert.Equal(new Shape(256, K), WeightSplitting.Resolve("w.rows256-256", own.GetValueOrDefault)!.Shape);
        Assert.Equal(new Shape(4, 2, K), WeightSplitting.Resolve("bank.expertrows6-2", own.GetValueOrDefault)!.Shape);
        Assert.Null(WeightSplitting.Resolve("w", own.GetValueOrDefault));
        Assert.Null(WeightSplitting.Resolve("w.rows256", own.GetValueOrDefault));        // no row count
        Assert.Null(WeightSplitting.Resolve("w.rows256-257", own.GetValueOrDefault));    // past the last row
        Assert.Null(WeightSplitting.Resolve("w.rows256-0", own.GetValueOrDefault));
        Assert.Null(WeightSplitting.Resolve("w.rows+1-2", own.GetValueOrDefault));
        Assert.Null(WeightSplitting.Resolve("w.expertrows0-2", own.GetValueOrDefault));  // not a bank
        Assert.Null(WeightSplitting.Resolve("missing.rows0-2", own.GetValueOrDefault));
        Assert.Null(WeightSplitting.Resolve("bank.expertrows6-3", own.GetValueOrDefault));
    }

    private static ComputeGraph SplitKindGraph(string kind)
    {
        switch (kind)
        {
            case "rows":
            {
                var tg = new TestGraph();
                tg.B.Output("y", tg.B.MatMul(tg.InF("x", TestGraph.T, K), tg.WF("w", Kit.Rand(2000 * K, 7, 0.1f), 2000, K)));
                return tg.B.Build();
            }
            case "table":
            {
                var tg = new TestGraph();
                var table = tg.WF("embd", Kit.Rand(1000 * K, 6, 0.1f), 1000, K);
                tg.B.Output("logits", tg.B.MatMul(tg.B.Gather(table, tg.In("ids", DataType.I32, TestGraph.T)), table));
                return tg.B.Build();
            }
            case "expert-rows":
                return MoeGraph(32, out _, out _, out _, out _, out _);
            case "expert-ranges":
                return MoeGraph(2, out _, out _, out _, out _, out _);
            default:
            {
                var tg = new TestGraph();
                var bank = tg.WF("bank", Kit.Rand(4 * 512 * K, 17, 0.2f), 4, 512, K);
                tg.B.Output("y", tg.B.Emit1("MatMulId", [tg.InF("x", TestGraph.T, K), bank, tg.In("ids", DataType.I32, TestGraph.T, 2)]));
                return tg.B.Build();
            }
        }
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
            DeviceReserveBytes = 0,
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
    private const int Slots = 3;

    /// <summary>One routed MoE layer: gate / up over [Experts, inner, K], their product, down over [Experts, K, inner], the weighted slot sum.</summary>
    private static ComputeGraph MoeGraph(int inner, out Value x, out Value ids, out Value slotWeights, out Value gate, out Value down)
    {
        var tg = new TestGraph();
        x = tg.InF("x", TestGraph.T, K);
        ids = tg.In("ids", DataType.I32, TestGraph.T, Slots);
        slotWeights = tg.InF("slot_weights", TestGraph.T, Slots);
        using var _ = tg.B.Group("layers.0");
        var h = tg.B.MatMul(x, tg.WF("dense", Kit.Rand(K * K, 1, 0.2f), K, K));
        gate = tg.WF("gate", Kit.Rand(Experts * inner * K, 11, 0.2f), Experts, inner, K);
        var up = tg.WF("up", Kit.Rand(Experts * inner * K, 12, 0.2f), Experts, inner, K);
        down = tg.WF("down", Kit.Rand(Experts * K * inner, 13, 0.2f), Experts, K, inner);
        var g = tg.B.Emit1("MatMulId", [h, gate, ids]);
        var u = tg.B.Emit1("MatMulId", [h, up, ids]);
        var d = tg.B.Emit1("MatMulId", [tg.B.Mul(g, u), down, ids]);
        var weighted = tg.B.Mul(d, tg.B.Reshape(slotWeights, 0, Slots, 1));
        var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(weighted, 0, 2, 1)]);
        tg.B.Output("y", tg.B.Add(h, tg.B.Reshape(summed, 0, K)));
        return tg.B.Build();
    }

    /// <summary>Every expert in both slot orders, the pieces' edges, one row alone.</summary>
    private static void AssertSameMoeResults(ComputeGraph g, ComputeGraph split, Value x, Value ids, Value slotWeights)
    {
        int[] picked = [0, 15, 7, 3, 4, 12, 11, 8, 1, 5, 9, 13, 2, 6, 10, 14, 15, 0];
        AssertSameResults(g, split, new Dictionary<Value, byte[]>
        {
            [x] = Bytes(Kit.Rand(6 * K, 3)),
            [ids] = Bytes(picked),
            [slotWeights] = Bytes(Kit.Rand(6 * Slots, 4)),
        }, Kit.P(6));
        AssertSameResults(g, split, new Dictionary<Value, byte[]>
        {
            [x] = Bytes(Kit.Rand(K, 5)),
            [ids] = Bytes([12, 3, 7]),
            [slotWeights] = Bytes([0.5f, 0.3f, 0.2f]),
        }, Kit.P(1));
    }

    [Fact]
    public void ExpertBankRowPiecesKeepTheRoutersIds()
    {
        const int inner = 32;
        var g = MoeGraph(inner, out var x, out var ids, out var slotWeights, out var gate, out var down);
        long limit = 5L * inner * K * 4;   // 5 experts fit; rows of all 16: gate / up 10 of 32 → 4 pieces of 8, down 20 of 64 → 4 of 16

        var split = WeightSplitting.Split(g, limit);

        Assert.Equal([(0L, 8L), (8L, 8L), (16L, 8L), (24L, 8L)], WeightSplitting.ExpertRowRanges(gate.Weight!, limit, wholeBank: true));
        Assert.Equal(4, WeightSplitting.ExpertRowRanges(down.Weight!, limit, wholeBank: true)!.Count);
        Assert.Equal(3 * 4, Count(split, "MatMulId"));
        Assert.Equal(3, Count(split, "Concat"));
        Assert.Equal(0, Count(split, "Where"));
        Assert.Equal(0, Count(split, "Sub"));
        // Each piece computes only its rows, from the router's ids themselves (sparse expert compilations can take them).
        Assert.All(split.Nodes.Where(n => n.Op.Name == "MatMulId"), n =>
        {
            Assert.Same(ids, n.Inputs[2]);
            Assert.Equal(Experts, n.Inputs[1].Shape[0].Fixed);
            Assert.True(PlacementPlanner.IsRoutedExpertProduct(n));
        });
        Assert.All(split.Weights, v => Assert.True(v.Weight!.ByteSize <= limit, $"{v} exceeds the limit"));
        Assert.Equal(g.Weights.Sum(v => v.Weight!.ByteSize), split.Weights.Sum(v => v.Weight!.ByteSize));
        AssertSameMoeResults(g, split, x, ids, slotWeights);
    }

    [Fact]
    public void ExpertBankPiecesGiveEachSlotItsExpert()
    {
        // gate / up [16, 2, 64]: a row of all experts (4 KiB) exceeds the limit, 4 experts fit → expert ranges; down [16, 64, 2] by rows.
        const int inner = 2;
        var g = MoeGraph(inner, out var x, out var ids, out var slotWeights, out var gate, out var down);
        long limit = 4L * inner * K * 4;

        var split = WeightSplitting.Split(g, limit);

        Assert.Null(WeightSplitting.ExpertRowRanges(gate.Weight!, limit, wholeBank: true));
        var experts = WeightSplitting.Ranges(gate, limit)!;
        var rows = WeightSplitting.ExpertRowRanges(down.Weight!, limit, wholeBank: true)!;
        Assert.Equal([(0L, 4L), (4L, 4L), (8L, 4L), (12L, 4L)], experts);
        Assert.Equal(2 * experts.Count + rows.Count, Count(split, "MatMulId"));
        Assert.Equal(2 * (experts.Count - 1), Count(split, "Where"));
        // gate and up share the pieces' ids (the dual gate / up form needs one ids input) and masks.
        Assert.Equal(experts.Count - 1, Count(split, "Sub"));
        Assert.Equal(experts.Count - 1, Count(split, "GreaterEqual"));
        Assert.All(split.Weights, v => Assert.True(v.Weight!.ByteSize <= limit, $"{v} exceeds the limit"));
        Assert.All(split.Nodes.Where(n => n.Op.Name == "MatMulId"), n => Assert.True(PlacementPlanner.IsRoutedExpertProduct(n)));
        AssertSameMoeResults(g, split, x, ids, slotWeights);
    }

    [Theory]
    [InlineData(32, 3000L, false)]   // an expert of 8 KiB: rows of all 4 experts fit 2 at a time → 16 pieces [4, 2, 64]
    [InlineData(512, 4096L, false)]  // 128 such pieces would be needed: 32 pieces of 16 rows per expert, each split again by rows
    [InlineData(64, 1100L, true)]    // Q8_0 (68 bytes a row): 4 experts' rows fit 4 at a time → 16 pieces
    public void SingleExpertAboveTheLimitSplitsByRowsOfEveryExpert(int n, long limit, bool quantized)
    {
        const int experts = 4;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, K);
        var ids = tg.In("ids", DataType.I32, TestGraph.T, 2);
        var bank = quantized
            ? tg.W("bank", DataType.Q8_0, new Shape(experts, n, K), Q8Rows(experts * n, K, 17))
            : tg.WF("bank", Kit.Rand(experts * n * K, 17, 0.2f), experts, n, K);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, bank, ids]));
        var g = tg.B.Build();
        Assert.True(bank.Weight!.ByteSize / experts > limit);
        Assert.Null(WeightSplitting.Ranges(bank, limit));

        var split = WeightSplitting.Split(g, limit);

        Assert.All(split.Weights, v => Assert.True(v.Weight!.ByteSize <= limit, $"{v} exceeds the limit"));
        Assert.Equal(bank.Weight!.ByteSize, split.Weights.Sum(v => v.Weight!.ByteSize));
        // Each piece computes only its rows, from the router's ids themselves.
        Assert.All(split.Nodes.Where(m => m.Op.Name == "MatMulId"), m => Assert.Same(ids, m.Inputs[2]));
        Assert.Equal(0, Count(split, "Where"));
        if (WeightSplitting.ExpertRowRanges(bank.Weight!, limit, wholeBank: true) is { } rows)
        {
            Assert.Equal(rows.Count, Count(split, "MatMulId"));
            Assert.Equal(1, Count(split, "Concat"));
        }
        else
        {
            // 32 pieces of 16 rows per expert, each split again into 4 pieces of 4 rows of all experts (nested concatenations).
            Assert.Equal(32, WeightSplitting.ExpertRowRanges(bank.Weight!, limit, wholeBank: false)!.Count);
            Assert.Equal(32 * 4, Count(split, "MatMulId"));
            Assert.Equal(32 + 1, Count(split, "Concat"));
        }

        int[] picked = [0, 3, 2, 1, 1, 0, 3, 3, 2, 2];
        AssertSameResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(5 * K, 18)), [ids] = Bytes(picked) }, Kit.P(5));
    }

    [Fact]
    public void ExpertBankPiecesStayInTheRoutedExpertGroup()
    {
        const int inner = 2;
        var g = MoeGraph(inner, out var x, out var ids, out var slotWeights, out var gate, out var down);
        long limit = 4L * inner * K * 4;
        using var device = new LargestBufferDevice(Kit.Device, limit);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        long dense = K * K * 4;
        var placement = new PlacementOptions
        {
            // Room for the dense weight and the transfers, not for the experts: they go to the fallback.
            Devices = [new DeviceSlot { Device = device, MemoryLimit = dense + 12 * 1024 }],
            Fallback = new DeviceSlot { Device = fallback },
            Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4, DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot } },
            DeviceReserveBytes = 0,
            SegmentReserveBytes = 0,
            SplitExperts = true,
        };

        using var model = CompiledModel.Compile(g, placement);

        int experts = WeightSplitting.Ranges(gate, limit)!.Count;
        int rows = WeightSplitting.ExpertRowRanges(down.Weight!, limit, wholeBank: true)!.Count;
        Assert.Equal(1, model.Plan.GroupDevice["layers.0" + PlacementPlanner.ExpertGroupSuffix]);
        Assert.Equal(0, model.Plan.GroupDevice["layers.0"]);
        var onFallback = model.Plan.Segments.Where(s => s.DeviceSlot == 1).SelectMany(s => s.Nodes).ToList();
        Assert.Equal(2 * experts + rows, onFallback.Count(n => n.Op.Name == "MatMulId"));
        Assert.Equal(2 * (experts - 1), onFallback.Count(n => n.Op.Name == "Where"));
        Assert.Equal(1, onFallback.Count(n => n.Op.Name == "Concat"));
        Assert.DoesNotContain(model.Plan.Segments.Where(s => s.DeviceSlot == 0).SelectMany(s => s.Nodes), n => n.Op.Name == "MatMulId");

        float[] input = Kit.Rand(2 * K, 8);
        int[] picked = [0, 9, 15, 4, 3, 12];
        float[] weights = [0.5f, 0.25f, 0.25f, 0.6f, 0.3f, 0.1f];
        float[] Run(CompiledModel m)
        {
            Kit.Set(m, m.Graph.Inputs.First(v => v.Name == "x"), input);
            Kit.Set(m, m.Graph.Inputs.First(v => v.Name == "ids"), picked);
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
        Assert.Single(split.Weights, v => v.Name == "codebooks");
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

    /// <summary>
    /// Compiles both graphs on the CPU and asserts that every output of <paramref name="optimized"/> is within <paramref name="tolerance"/>
    /// (relative to the largest magnitude) of <paramref name="original"/>'s: for splits whose pieces another kernel computes (grouped
    /// convolutions with fewer groups) or that sum in another order (transposed convolutions by input channels).
    /// </summary>
    private static void AssertCloseResults(ComputeGraph original, ComputeGraph optimized, IReadOnlyDictionary<Value, byte[]> inputs, RunParameters p, float tolerance = 1e-5f)
    {
        using var a = Kit.Compile(original);
        using var b = Kit.Compile(optimized);
        foreach (var (v, data) in inputs)
        {
            a.SetInput(v, data);
            b.SetInput(v, data);
        }

        a.Run(p);
        b.Run(p);
        foreach (var name in original.Outputs.Keys)
        {
            var expected = Kit.Out(a, name, p);
            var actual = Kit.Out(b, name, p);
            float scale = expected.Max(MathF.Abs);
            Assert.True(scale > 0);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance * scale, $"output '{name}'[{i}]: {actual[i]} vs {expected[i]}");
            }
        }
    }

    [Theory]
    [InlineData(4, true)]    // [64, 4, 3, 3]: 16 channels (2304 bytes) per group, one group per piece
    [InlineData(4, false)]
    [InlineData(64, true)]   // depthwise [64, 1, 3, 3] over 64 channels: 36 bytes a channel, 4 pieces of 16 groups
    public void GroupedConvolutionPiecesTakeWholeGroups(int groups, bool bias)
    {
        const int o = 64, c = 16;
        int cg = c * (groups == 64 ? 4 : 1) / groups;   // the depthwise case has 64 input channels
        int inputs = cg * groups;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, inputs, 6, 6);
        var w = tg.WF("w", Kit.Rand(o * cg * 9, 51, 0.2f), o, cg, 3, 3);
        Value[] operands = bias ? [x, w, tg.WF("b", Kit.Rand(o, 52), o)] : [x, w];
        tg.B.Output("y", tg.B.Emit1("Conv", operands, Attributes.From(("pads", new long[] { 1, 1, 1, 1 }), ("groups", (long)groups))));
        var g = tg.B.Build();

        long limit = groups == 64 ? 600 : 3000;
        var split = WeightSplitting.Split(g, limit);

        Assert.Equal(4, Count(split, "Conv"));
        Assert.Equal(4, Count(split, "Slice"));
        Assert.All(split.Nodes.Where(n => n.Op.Name == "Conv"), n => Assert.Equal(groups / 4, n.Attributes.Get("groups", 1L)));
        Assert.All(split.Weights, v => Assert.True(v.Weight!.ByteSize <= limit, $"{v} exceeds the limit"));
        AssertCloseResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(2 * inputs * 36, 53)) }, Kit.P(2));
    }

    [Fact]
    public void GroupedConv1dPiecesTakeWholeGroups()
    {
        const int o = 48, c = 16, groups = 4;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, c);
        tg.B.Output("y", tg.B.Emit1("Conv1d", [x, tg.WF("w", Kit.Rand(o * (c / groups) * 3, 61, 0.2f), o, c / groups, 3), tg.WF("b", Kit.Rand(o, 62), o)],
            Attributes.From(("pad_left", 2L), ("groups", (long)groups))));
        var g = tg.B.Build();

        var split = WeightSplitting.Split(g, 2 * 12 * 4 * 3 * 4);   // two groups of 12 channels

        Assert.Equal(2, Count(split, "Conv1d"));
        AssertCloseResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(10 * c, 63)) }, Kit.P(10));
    }

    [Theory]
    [InlineData(1)]   // by input channels, the partial outputs summed
    [InlineData(4)]   // by whole groups, concatenated
    public void ConvTransposePieces(int groups)
    {
        const int c = 32, og = 8;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, c, 5, 5);
        var w = tg.WF("w", Kit.Rand(c * og * 9, 71, 0.2f), c, og, 3, 3);
        tg.B.Output("y", tg.B.Emit1("ConvTranspose", [x, w, tg.WF("b", Kit.Rand(og * groups, 72), og * groups)],
            Attributes.From(("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 }), ("groups", (long)groups))));
        var g = tg.B.Build();

        long limit = 8 * og * 9 * 4;   // 8 input channels
        var split = WeightSplitting.Split(g, limit);

        Assert.Equal(4, Count(split, "ConvTranspose"));
        Assert.Equal(groups == 1 ? 3 : 0, Count(split, "Add"));
        Assert.Equal(groups == 1 ? 0 : 1, Count(split, "Concat"));
        Assert.All(split.Weights, v => Assert.True(v.Weight!.ByteSize <= limit, $"{v} exceeds the limit"));
        AssertCloseResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(2 * c * 25, 73)) }, Kit.P(2));
    }

    [Fact]
    public void ConvTranspose1dPiecesSumTheirInputChannels()
    {
        const int c = 32, o = 12;
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, c);
        tg.B.Output("y", tg.B.Emit1("ConvTranspose1d", [x, tg.WF("w", Kit.Rand(c * o * 4, 81, 0.2f), c, o, 4), tg.WF("b", Kit.Rand(o, 82), o)],
            Attributes.From(("stride", 2L), ("crop_left", 1L))));
        var g = tg.B.Build();

        var split = WeightSplitting.Split(g, 10 * o * 4 * 4);   // 10 input channels fit → 4 pieces of 8

        Assert.Equal(4, Count(split, "ConvTranspose1d"));
        AssertCloseResults(g, split, new Dictionary<Value, byte[]> { [x] = Bytes(Kit.Rand(7 * c, 83)) }, Kit.P(7));
    }

    [Fact]
    public void DeformConvPiecesConcatenateTheirChannels()
    {
        const int o = 32, c = 4, n = 2;
        var tg = new TestGraph();
        var x = tg.InF("x", n, c, 6, 6);
        var offset = tg.InF("offset", n, 2 * 9, 6, 6);
        var mask = tg.InF("mask", n, 9, 6, 6);
        tg.B.Output("y", tg.B.Emit1("DeformConv", [x, tg.WF("w", Kit.Rand(o * c * 9, 91, 0.2f), o, c, 3, 3), offset, tg.WF("b", Kit.Rand(o, 92), o), mask],
            Attributes.From(("pads", new long[] { 1, 1, 1, 1 }))));
        var g = tg.B.Build();

        var split = WeightSplitting.Split(g, 9 * c * 9 * 4);   // 9 channels fit → 4 pieces of 8

        Assert.Equal(4, Count(split, "DeformConv"));
        AssertCloseResults(g, split, new Dictionary<Value, byte[]>
        {
            [x] = Bytes(Kit.Rand(n * c * 36, 93)),
            [offset] = Bytes(Kit.Rand(n * 18 * 36, 94, 2f)),
            [mask] = Bytes(Kit.Rand(n * 9 * 36, 95)),
        }, Kit.P(1));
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
