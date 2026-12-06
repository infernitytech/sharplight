using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Conv epilogues absorb the fake-quantization chains of a static QDQ CNN (#1923, <see cref="OutputEpilogue.Tail"/>): a ResNet-style
/// stem conv and a pair of blocks with both forms of the chain — <c>Clip[0, 127](Round(Div))</c> as #1903's requantize rewrite leaves it, and
/// <c>QDQ → Relu → QDQ</c> as an importer writes it — residual Adds of dequantized codes (<c>Mul(codes, d)</c>, also read by the next conv)
/// and a final QDQ before a max pool. Every chain ends in a conv's epilogue (only the input's QDQ stays a <see cref="FakeQuantOp"/>, no elementwise step is
/// left), and the outputs equal bit for bit those of the same graph with a <c>· 1</c> after every conv, which keeps the chains out of the
/// epilogues (separate <see cref="FakeQuantOp"/> / Add / Mul steps; the same conv kernels). NCHW and channels-last, direct and Winograd convs:
/// the tests run Winograd from a batch of <see cref="WinogradConvOp.AutoMinBatch"/> on every tier (with AVX-512 <c>auto</c> starts at
/// <see cref="WinogradConvOp.AutoMinBatch512"/>, which no case reaches, #1932), so they toggle <see cref="WinogradConvOp.Policy"/> and run
/// in <see cref="CpuThreadsCollection"/> with the other tests that do.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class ConvFakeQuantEpilogueTests
{
    private const int H = 16;
    private const int W = 16;

    [Theory]
    [InlineData(1, 16, false)]
    [InlineData(1, 16, true)]
    [InlineData(2, 16, true)]
    [InlineData(4, 32, false)]
    [InlineData(4, 32, true)]
    public void QdqChainsAreConvEpilogues(int n, int c, bool channelsLast)
    {
        var x = Kit.Rand(n * c * H * W, 71, 4f);
        var prev = WinogradConvOp.Policy;
        WinogradConvOp.Policy = WinogradConvOp.AutoMinBatch.ToString(System.Globalization.CultureInfo.InvariantCulture);
        (float[] Y, CpuOp[] Ops) fused, reference;
        try
        {
            fused = Run(Build(c, breakFusion: false), x, n, channelsLast);
            reference = Run(Build(c, breakFusion: true), x, n, channelsLast);
        }
        finally
        {
            WinogradConvOp.Policy = prev;
        }

        Assert.True(fused.Ops.OfType<FakeQuantOp>().Count() == 1, string.Join(", ", fused.Ops.Select(o => o.Name)));
        Assert.Empty(fused.Ops.OfType<BinaryOp>());
        Assert.Empty(fused.Ops.OfType<UnaryOp>());
        Assert.True(reference.Ops.OfType<FakeQuantOp>().Count() >= 6, string.Join(", ", reference.Ops.Select(o => o.Name)));
        Assert.All(fused.Ops.Where(o => o.Name.StartsWith("Conv", StringComparison.Ordinal)), o => Assert.Contains("+FakeQuant", o.Name, StringComparison.Ordinal));
        if (channelsLast && c >= WinogradConvOp.MinChannels && n >= WinogradConvOp.AutoMinBatch && CpuIsa.Use256)
        {
            Assert.Contains(fused.Ops, o => o.Name.StartsWith("Conv.wino", StringComparison.Ordinal));
        }

        Assert.Equal(reference.Y.Length, fused.Y.Length);
        for (int i = 0; i < fused.Y.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(reference.Y[i]) == BitConverter.SingleToInt32Bits(fused.Y[i]), $"y[{i}] {fused.Y[i]} vs {reference.Y[i]} (N={n} C={c} cl={channelsLast})");
        }

        Assert.Contains(fused.Y, v => v != 0);
    }

    private static (Value X, ComputeGraph Graph) Build(int c, bool breakFusion)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", SpatialKit.DSym(c, H, W));
        var one = tg.WF("one", [1f], 1);
        var p1 = Attributes.From(("pads", new long[] { 1, 1, 1, 1 }));
        int k = 0;
        Value Scale(float s) => tg.WF($"s{k++}", [s], 1);
        Value Codes(Value v, Value s, float lo) => b.Emit1("Clip", [b.Unary("Round", b.Binary("Div", v, s))], Attributes.From(("min", lo), ("max", 127f)));
        Value Qdq(Value v, Value s) => b.Mul(Codes(v, s, -128f), s);
        Value Conv(Value v, int seed)
        {
            var y = b.Emit1("Conv", [v, tg.WF($"w{seed}", Kit.Rand(c * c * 9, seed, 0.3f), c, c, 3, 3), tg.WF($"b{seed}", Kit.Rand(c, seed + 50), c)], p1);
            return breakFusion ? b.Mul(y, one) : y;
        }

        // Input quantization and a stem conv; the stem's dequantized codes are block 1's identity path (in the convs' layout).
        var qx = Codes(xin, Scale(0.05f), -128f);
        var s0 = Scale(2f);
        var q0 = Codes(Conv(qx, 71), s0, 0f);
        var r0 = b.Mul(q0, s0);

        // Block 1 (rewritten form): conv → Clip[0, 127] codes → conv → QDQ → + identity → Clip[0, 127] codes.
        var q1 = Codes(Conv(q0, 72), Scale(2.5f), 0f);
        var s3 = Scale(1.5f);
        var q3 = Codes(b.Add(Qdq(Conv(q1, 73), Scale(3f)), r0), s3, 0f);
        var r3 = b.Mul(q3, s3);

        // Block 2 (importer form): conv → QDQ → Relu → QDQ → + identity → QDQ.
        var s4 = Scale(2f);
        var t4 = Qdq(b.Unary("Relu", Qdq(Conv(q3, 74), s4)), s4);
        var y = Qdq(b.Add(t4, r3), Scale(1.25f));

        // A max pool at the end (as ResNet's pools): an elementwise chain into a segment output keeps the planner NCHW.
        b.Output("y", b.Emit1("Pool", [y], Attributes.From(
            ("mode", "max"), ("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 }),
            ("dilations", new long[] { 1, 1 }), ("ceil_mode", false), ("count_include_pad", false))));
        return (xin, b.Build());
    }

    private static (float[] Y, CpuOp[] Ops) Run((Value X, ComputeGraph Graph) g, float[] x, int n, bool channelsLast)
    {
        var disabled = new HashSet<string> { DeviceFeatures.IntDot };
        if (!channelsLast)
        {
            disabled.Add(DeviceFeatures.ChannelsLast);
        }

        using var m = CompiledModel.Compile(g.Graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Kit.Device }],
            Compile = new CompileOptions { MaxTokens = n, ContextLength = 64, DisabledFeatures = disabled },
            DeviceReserveBytes = 0,
        });
        var p = Kit.P(n);
        Kit.Set(m, g.X, x);
        m.Run(p);
        return (Kit.Out(m, "y", p), [.. m.Segments.OfType<CpuCompiledSegment>().Single().Ops]);
    }
}
