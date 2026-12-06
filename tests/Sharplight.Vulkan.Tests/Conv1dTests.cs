using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>The Conv1d op on the device against the CPU provider, over a symbolic time axis.</summary>
public sealed class Conv1dTests
{
    [Theory]
    [InlineData(12, 20, 7, 1, 1, 3, 3, 1, true, "f32", false)]
    [InlineData(10, 10, 3, 1, 1, 1, 1, 1, true, "f16", false)]
    [InlineData(8, 8, 7, 1, 1, 3, 3, 8, true, "f16", false)]
    [InlineData(6, 12, 4, 1, 1, 2, 1, 2, false, "f32", false)]
    [InlineData(5, 5, 3, 1, 3, 3, 3, 5, true, "f32", false)]
    [InlineData(6, 8, 7, 1, 1, 3, 3, 1, true, "f32", true)]
    [InlineData(6, 8, 7, 1, 1, 6, 0, 1, false, "f32", true)]
    public void MatchesTheCpu(int channels, int outputs, int taps, int stride, int dilation, int padLeft, int padRight, int groups, bool bias, string wtype, bool reflect)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels);
        var inputs = new List<Value> { x, tg.RandW("w", DataType.Get(wtype), 0.4f, outputs, channels / groups, taps) };
        if (bias)
        {
            inputs.Add(tg.RandW("b", DataType.F32, 1f, outputs));
        }

        var attributes = Attributes.From(("stride", (long)stride), ("pad_left", (long)padLeft), ("pad_right", (long)padRight), ("dilation", (long)dilation), ("groups", (long)groups),
            ("pad_mode", reflect ? "reflect" : "zeros"));
        tg.B.Output("y", tg.B.Emit1("Conv1d", inputs, attributes));
        // Reflect padding at 1 step: the signal is shorter than the padding (zero-extended first, as transformers' _pad1d).
        var steps = new[] { 1, 17, 64 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * channels, 30 + i)))).ToList();
        Diff.Check("Conv1d", tg.B.Build(), steps, 2e-4, 1e-4, maxTokens: 64, what: $"{channels}->{outputs} k{taps} g{groups} {wtype}{(reflect ? " reflect" : "")}");
    }

    /// <summary>
    /// Dense convolutions wide enough for the GEMMs (#939): from 16 output rows (128 on Metal for weights under 2^13 elements, #1860: the
    /// 48 → 64 k2 case's 128-row step) an im2col copy and the matmul kernels of the weight's type,
    /// fewer rows on the direct kernel. f16 kernels take f16 activations there, as matmuls on f16 weights do. With
    /// <c>SHARPLIGHT_CONV1D_GEMM_MIN_ROWS=1</c> the 3-row step of the k7 reflect case checks the im2col form of a signal not longer than the padding.
    /// Wide products (the 256-channel cases, #985) take the im2col form at every row count: 1-8 rows on the matvecs, 12 rows on the split-K GEMM.
    /// </summary>
    [Theory]
    [InlineData(64, 96, 3, 1, 1, 1, "zeros", "f32", 2e-4)]
    [InlineData(64, 96, 3, 2, 1, 1, "zeros", "f32", 2e-4)]
    [InlineData(32, 64, 4, 2, 1, 2, "zeros", "f32", 2e-4)]
    [InlineData(48, 64, 2, 1, 2, 1, "reflect", "f32", 2e-4)]
    [InlineData(32, 64, 7, 1, 1, 3, "reflect", "f32", 2e-4)]
    [InlineData(64, 96, 3, 2, 1, 1, "zeros", "f16", 3e-3)]
    [InlineData(256, 288, 3, 1, 1, 1, "zeros", "f32", 2e-4)]
    [InlineData(256, 288, 3, 2, 1, 1, "reflect", "f32", 2e-4)]
    [InlineData(256, 288, 3, 1, 1, 1, "zeros", "f16", 3e-3)]
    public void GemmFormMatchesTheCpu(int channels, int outputs, int taps, int stride, int dilation, int pad, string padMode, string wtype, double tolerance)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels);
        Value[] inputs = [x, tg.RandW("w", DataType.Get(wtype), 0.2f, outputs, channels, taps), tg.RandW("b", DataType.F32, 1f, outputs)];
        var attributes = Attributes.From(("stride", (long)stride), ("pad_left", (long)pad), ("pad_right", (long)pad), ("dilation", (long)dilation),
            ("pad_mode", padMode));
        tg.B.Output("y", tg.B.Emit1("Conv1d", inputs, attributes));
        var steps = new[] { 1, 3, 8, 12, 40, 128 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * channels, 50 + i)))).ToList();
        Diff.Check("Conv1d.gemm", tg.B.Build(), steps, tolerance, tolerance, maxTokens: 128,
            what: $"{channels}->{outputs} k{taps} s{stride} d{dilation} {padMode} {wtype}");
    }
}
