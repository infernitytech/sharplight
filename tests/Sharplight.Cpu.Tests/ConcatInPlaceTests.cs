using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Channel concats written in place (#291): a C2f-style block (the halves of a conv output split as views, a 3x3 conv, a shortcut
/// Add, a depthwise conv and a Sigmoid), an SPPF-style block (a conv and two max pools of it) and a neck (a strided conv,
/// nearest upsampling, a concat with a concat output and a conv plus a strided addend). Both Adds are conv epilogues that
/// read their addend at its own pixel stride (#310), and every producer writes into its concat's buffer, so only the neck's
/// concat copies (the concat output); results equal the NCHW lowering (channels-last off).
/// </summary>
public class ConcatInPlaceTests
{
    private const int H = 16;
    private const int W = 20;
    private const int C = 16;

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void ProducersWriteIntoTheirConcat(int N) => Check(N);

    /// <summary>Builds and runs the graph channels-last and NCHW; asserts equal results and the concat copies left.</summary>
    internal static void Check(int N, bool winograd = false)
    {
        var x = Kit.Rand(N * H * W * C, 61);
        var (graph, xin) = Build();
        var p = Kit.P(N);
        (float[] Y, int Concats, int Winograd, int Adds) Run(bool channelsLast)
        {
            using var m = Compile(graph, channelsLast);
            Kit.Set(m, xin, x);
            m.Run(p);
            var segment = m.Segments.OfType<CpuCompiledSegment>().Single();
            return (Kit.Out(m, "y", p), segment.Ops.OfType<ConcatOp>().Count(), segment.Ops.OfType<WinogradConvOp>().Count(),
                segment.Ops.OfType<BinaryOp>().Count());
        }

        var expected = Run(false);
        var actual = Run(true);
        Kit.AssertClose(expected.Y, actual.Y, 1e-4, 1e-4, $"N={N}");

        // cat1 and cat2 need no step; cat3 copies cat2 (a concat output).
        // Without channels-last kernels (the scalar tier) every concat copies.
        bool inPlace = !DiagnosticSwitches.NoConcatInPlace && Kit.Device.EnabledFeatures.Contains(DeviceFeatures.ChannelsLast);
        Assert.Equal(inPlace ? 1 : 3, actual.Concats);

        // Both shortcut Adds (after the 3x3 conv's Relu, and the residual conv's addend at the concat's pixel stride) are conv
        // epilogues reading their addend at its own pixel stride (#310).
        if (inPlace)
        {
            Assert.Equal(0, actual.Adds);
        }
        if (winograd && inPlace)
        {
            Assert.True(actual.Winograd > 0, "no Winograd conv");
        }
    }

    /// <summary>
    /// Concats of two convs over a width of 1 (and a 1x1 spatial size) compile and match NCHW: such channel ranges have no
    /// uniform pixel stride, so the convs keep their own buffers.
    /// </summary>
    [Theory]
    [InlineData(1, 16, 1)]
    [InlineData(2, 16, 1)]
    [InlineData(1, 1, 1)]
    [InlineData(2, 1, 1)]
    [InlineData(2, 1, 16)]
    public void WidthOneConcatsCompile(int n, int h, int w)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, h, w, C);
        var xp = b.Permute(xin, 0, 3, 1, 2);
        var c1 = b.Unary("Relu", b.Emit1("Conv", [xp, tg.WF("w1", Kit.Rand(32 * C, 62, 0.3f), 32, C, 1, 1)]));
        var c2 = b.Unary("Relu", b.Emit1("Conv", [xp, tg.WF("w2", Kit.Rand(32 * C, 63, 0.3f), 32, C, 1, 1)]));
        b.Output("y", b.Emit1("Conv", [b.Concat(1, c1, c2), tg.WF("w3", Kit.Rand(8 * 64, 64, 0.1f), 8, 64, 1, 1)]));
        var graph = b.Build();
        var x = Kit.Rand(n * h * w * C, 61);
        var p = Kit.P(n);
        float[] Run(bool channelsLast)
        {
            using var m = Compile(graph, channelsLast);
            Kit.Set(m, xin, x);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        Kit.AssertClose(Run(false), Run(true), 1e-4, 1e-4, $"N={n} H={h} W={w}");
    }

    /// <summary>
    /// A PSA-style block (#341): the conv output's halves a / b as Split views, b read by an attention-like branch
    /// (b + conv(b)), and the ffn residual o = b' + conv(conv(b')) written into the concat [a, o] over b's channels. The source
    /// conv writes into the concat too, so no concat step is left. With <paramref name="lateReader"/> a conv of b runs after the
    /// ffn's writer (a third concat input): b is then still live when o would be written, so o keeps its buffer and the concat
    /// copies it. Results equal the NCHW lowering.
    /// </summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(1, true)]
    [InlineData(2, true)]
    public void SplitSourceUnderAnOverlappingInput(int n, bool lateReader)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, H, W, C);
        var pad1 = Attributes.From(("pads", new long[] { 1, 1, 1, 1 }));
        var cv1 = b.Emit1("Conv", [b.Permute(xin, 0, 3, 1, 2), tg.WF("w1", Kit.Rand(64 * C, 71, 0.3f), 64, C, 1, 1)]);
        var a = b.Slice(cv1, 1, 0, 32);
        var half = b.Slice(cv1, 1, 32, 32);
        var attn = b.Add(half, b.Emit1("Conv", [half, tg.WF("w2", Kit.Rand(32 * 32 * 9, 72, 0.1f), 32, 32, 3, 3)], pad1));
        var f0 = b.Unary("Relu", b.Emit1("Conv", [attn, tg.WF("w3", Kit.Rand(32 * 32, 73, 0.2f), 32, 32, 1, 1)]));
        var o = b.Add(attn, b.Emit1("Conv", [f0, tg.WF("w4", Kit.Rand(32 * 32, 74, 0.2f), 32, 32, 1, 1)]));
        Value[] parts = lateReader
            ? [a, o, b.Unary("Relu", b.Emit1("Conv", [half, tg.WF("w5", Kit.Rand(16 * 32, 75, 0.2f), 16, 32, 1, 1)]))]
            : [a, o];
        var cat = b.Concat(1, parts);
        int channels = lateReader ? 80 : 64;
        b.Output("y", b.Emit1("Conv", [cat, tg.WF("w6", Kit.Rand(8 * channels, 76, 0.1f), 8, channels, 1, 1)]));
        var graph = b.Build();
        var x = Kit.Rand(n * H * W * C, 77);
        var p = Kit.P(n);
        (float[] Y, int Concats) Run(bool channelsLast)
        {
            using var m = Compile(graph, channelsLast);
            Kit.Set(m, xin, x);
            m.Run(p);
            return (Kit.Out(m, "y", p), m.Segments.OfType<CpuCompiledSegment>().Single().Ops.OfType<ConcatOp>().Count());
        }

        var expected = Run(false);
        var actual = Run(true);
        Kit.AssertClose(expected.Y, actual.Y, 1e-4, 1e-4, $"N={n} late={lateReader}");
        bool inPlace = !DiagnosticSwitches.NoConcatInPlace && Kit.Device.EnabledFeatures.Contains(DeviceFeatures.ChannelsLast);
        Assert.Equal(inPlace && !lateReader ? 0 : 1, actual.Concats);
    }

    private static (ComputeGraph Graph, Value X) Build()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, H, W, C);
        var pad1 = Attributes.From(("pads", new long[] { 1, 1, 1, 1 }));
        var cv1 = b.Emit1("Conv", [b.Permute(xin, 0, 3, 1, 2), tg.WF("w1", Kit.Rand(64 * C, 62, 0.3f), 64, C, 1, 1)]);
        var s1 = b.Mul(cv1, b.Unary("Sigmoid", cv1));
        var a = b.Slice(s1, 1, 0, 32);
        var half = b.Slice(s1, 1, 32, 32);
        var m = b.Unary("Relu", b.Emit1("Conv", [half, tg.WF("w2", Kit.Rand(32 * 32 * 9, 63, 0.1f), 32, 32, 3, 3)], pad1));
        var add = b.Add(half, m);
        var dw = b.Emit1(
            "Conv", [add, tg.WF("w3", Kit.Rand(32 * 9, 64, 0.3f), 32, 1, 3, 3), tg.WF("b3", Kit.Rand(32, 65), 32)],
            Attributes.From(("groups", 32L), ("pads", new long[] { 1, 1, 1, 1 })));
        var sig = b.Unary("Sigmoid", dw);
        var cat1 = b.Concat(1, a, half, add, sig);

        var cv2 = b.Emit1("Conv", [cat1, tg.WF("w4", Kit.Rand(32 * 128, 66, 0.1f), 32, 128, 1, 1)]);
        var pool = Attributes.From(
            ("mode", "max"), ("kernel", new long[] { 5, 5 }), ("strides", new long[] { 1, 1 }), ("pads", new long[] { 2, 2, 2, 2 }),
            ("dilations", new long[] { 1, 1 }), ("ceil_mode", false), ("count_include_pad", false));
        var p1 = b.Emit1("Pool", [cv2], pool);
        var p2 = b.Emit1("Pool", [p1], pool);
        var cat2 = b.Concat(1, cv2, p1, p2);

        var down = b.Emit1(
            "Conv", [cat2, tg.WF("w5", Kit.Rand(32 * 96 * 9, 67, 0.05f), 32, 96, 3, 3)],
            Attributes.From(("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 })));
        var up = b.Emit1("Resize", [down], Attributes.From(("size", new long[] { H, W }), ("mode", "nearest"), ("coord", "asymmetric")));
        var res = b.Add(b.Emit1("Conv", [a, tg.WF("w6", Kit.Rand(32 * 32, 68, 0.2f), 32, 32, 1, 1)]), a);
        var cat3 = b.Concat(1, up, cat2, res);
        b.Output("y", b.Emit1("Conv", [cat3, tg.WF("w7", Kit.Rand(8 * 160, 69, 0.1f), 8, 160, 1, 1)]));
        return (b.Build(), xin);
    }

    private static CompiledModel Compile(ComputeGraph g, bool channelsLast)
    {
        var disabled = new HashSet<string> { DeviceFeatures.IntDot };
        if (!channelsLast)
        {
            disabled.Add(DeviceFeatures.ChannelsLast);
        }

        return CompiledModel.Compile(g, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Kit.Device }],
            Compile = new CompileOptions { MaxTokens = 2, ContextLength = 64, DisabledFeatures = disabled },
            DeviceReserveBytes = 0,
        });
    }
}
