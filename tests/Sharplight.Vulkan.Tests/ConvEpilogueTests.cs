using Sharplight.Runtime;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Elementwise consumers of a convolution computed in its store (conv epilogue fusion): an activation alone, and a
/// residual Add followed by an activation, on every conv kernel (cooperative-matrix and SIMT implicit GEMM with and
/// without split-K, depthwise).
/// </summary>
public sealed class ConvEpilogueTests
{
    [Theory]
    [InlineData(64, 20, 96, 3, 1, 1, true)]    // conv_cm (SIMT conv_gemm without matrix features), split-K reduce applies the epilogue
    [InlineData(256, 14, 128, 1, 1, 1, false)] // 1x1, activation only
    [InlineData(7, 24, 64, 5, 1, 1, true)]     // small K: SIMT conv_gemm
    [InlineData(32, 17, 32, 3, 2, 32, true)]   // depthwise, stride 2
    public void ResidualAddAndActivation(int c, int hw, int o, int k, int stride, int groups, bool residual)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        var w = tg.RandW("w", DataType.F32, 0.1f, o, c / groups, k, k);
        var bias = tg.RandW("b", DataType.F32, 1f, o);
        int pad = k / 2;
        var attrs = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }),
            ("dilations", new long[] { 1, 1 }), ("groups", (long)groups));
        var y = tg.B.Emit1("Conv", [x, w, bias], attrs);
        int ho = (hw + 2 * pad - k) / stride + 1;
        var r = tg.InF("r", TG.T, o, ho, ho);
        if (residual)
        {
            y = tg.B.Add(y, r);
        }

        tg.B.Output("y", tg.B.Unary(residual ? "Relu" : "Silu", y));
        var g = tg.B.Build();
        int[] batches = [1, 2];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * c * hw * hw, 70 + i)), (r, Rnd.F((long)n * o * ho * ho, 80 + i)))).ToArray();
        Diff.Check("Conv.epilogue", g, steps, atol: 2e-5, rtol: 1e-4, maxTokens: 2, what: $"C={c} {hw}x{hw} O={o} k{k} s{stride} g{groups}");
    }

    /// <summary>
    /// Scalar and per-channel operands in the store (#467): Mul by a scalar constant (RAFT's mask head), an Add of a per-channel
    /// [O, 1, 1] / [1, O, 1, 1] vector, with and without a residual, on every conv path; the group must not get a launch of its own.
    /// </summary>
    [Theory]
    [InlineData(64, 20, 96, 3, 1, 1, true, 3)]    // conv_cm / SIMT conv_gemm, split-K reduce applies the epilogue
    [InlineData(256, 14, 576, 1, 1, 1, false, 3)] // 1x1 (raft-large mask head shape class)
    [InlineData(7, 24, 64, 5, 1, 1, true, 4)]     // small K: SIMT conv_gemm
    [InlineData(32, 17, 32, 3, 2, 32, true, 4)]   // depthwise, stride 2
    [InlineData(48, 16, 4, 3, 1, 1, false, 3)]    // few output channels: conv_narrow
    [InlineData(48, 16, 4, 3, 1, 1, true, 4)]     // conv_narrow with a residual
    [InlineData(64, 20, 96, 3, 1, 1, true, 3, true)]   // SIMT conv_gemm (no f16 matrices), split-K reduce
    [InlineData(7, 24, 64, 5, 1, 1, false, 4, true)]   // SIMT conv_gemm, no split
    public void ScalarAndChannelOperands(int c, int hw, int o, int k, int stride, int groups, bool residual, int channelRank, bool simt = false)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        var w = tg.RandW("w", DataType.F32, 0.1f, o, c / groups, k, k);
        var bias = tg.RandW("b", DataType.F32, 1f, o);
        int pad = k / 2;
        var attrs = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }),
            ("dilations", new long[] { 1, 1 }), ("groups", (long)groups));
        var y = tg.B.Emit1("Conv", [x, w, bias], attrs);
        int ho = (hw + 2 * pad - k) / stride + 1;
        var r = tg.InF("r", TG.T, o, ho, ho);
        var scale = tg.Const("scale", [0.25f]);
        var shift = tg.RandW("shift", DataType.F32, 1f, channelRank == 4 ? [1, o, 1, 1] : [o, 1, 1]);
        y = tg.B.Mul(y, scale);
        if (residual)
        {
            y = tg.B.Add(y, r);
        }

        y = tg.B.Add(y, shift);
        tg.B.Output("y", tg.B.Unary("Relu", y));
        var g = tg.B.Build();
        int[] batches = [1, 2];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * c * hw * hw, 70 + i)), (r, Rnd.F((long)n * o * ho * ho, 80 + i)))).ToArray();
        ICompiledSegment? segment = null;
        IReadOnlySet<string>? disabled = simt ? new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixF16Small, DeviceFeatures.MatrixBF16 } : null;
        Diff.Check("Conv.epilogue.operands", g, steps, atol: 2e-5, rtol: 1e-4, maxTokens: 2, disabledFeatures: disabled,
            what: $"C={c} {hw}x{hw} O={o} k{k} s{stride} g{groups} rank{channelRank} simt={simt}",
            inspect: m =>
            {
                segment = m.Segments[0];
                ConvChannelsLastTests.SetProfile(segment);
            });
        if (segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            Assert.DoesNotContain(names, n => n.StartsWith("fused[", StringComparison.Ordinal));
            Assert.Contains(names, n => n.Contains("fused[Mul", StringComparison.Ordinal));
        }
    }

    /// <summary>The same operands on conv_cl (channels-last implicit GEMM, reduced precision where the device has f16 matrices).</summary>
    [Theory]
    [InlineData(64, 24, 128)] // split-K: the reduce applies the epilogue
    [InlineData(16, 160, 64)] // many tiles, no split: conv_cl's own store
    public void ScalarAndChannelOperandsChannelsLast(int c, int hw, int o)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        var w = tg.RandW("w", DataType.F32, 0.5f / MathF.Sqrt(c * 9), o, c, 3, 3);
        var attrs = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }), ("groups", 1L));
        var y = tg.B.Emit1("Conv", [x, w, tg.RandW("b", DataType.F32, 0.5f, o)], attrs);
        y = tg.B.Add(tg.B.Mul(y, tg.Const("scale", [0.25f])), tg.RandW("shift", DataType.F32, 1f, o, 1, 1));
        tg.B.Output("y", tg.B.Unary("Silu", y));
        var steps = new[] { new Step(1, 0, (x, Rnd.F((long)c * hw * hw, 91))), new Step(2, 0, (x, Rnd.F(2L * c * hw * hw, 92))) };
        ICompiledSegment? segment = null;
        Diff.Check("Conv.epilogue.operands.cl", tg.B.Build(), steps, atol: 2e-2, rtol: 1e-2, maxTokens: 2, allowReducedPrecision: true, what: "channels-last",
            inspect: m =>
            {
                segment = m.Segments[0];
                ConvChannelsLastTests.SetProfile(segment);
            });
        if (segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            Assert.DoesNotContain(names, n => n.StartsWith("fused[", StringComparison.Ordinal));
        }
    }
}
