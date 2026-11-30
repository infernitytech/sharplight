using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Fast matrix precision (<see cref="MatrixPrecision.Fast"/>) convolutions over channels-last f16 activations with per-item exponents
/// (conv_cl's scaled form): every 8-channel item is staged scaled by its own power of two, and the kernel rescales them per K step
/// and 16-pixel block, so the products keep TF32's range and about its precision (11 significant bits per input). Against the f32 CPU
/// oracle at TF32-class tolerances: tiles with one to four blocks per subgroup, partial tiles, groups, strides, dilation, no padding,
/// K splits, a symbolic batch, magnitudes far outside f16's range, channels whose magnitudes grow and shrink along K (the block scale
/// moves and converts the accumulators), all-zero channels and a fused residual epilogue. Each case checks that the scaled kernel ran
/// where the device has f16 matrices.
/// </summary>
public sealed class ConvChannelsLastScaledTests
{
    private static Value Conv(TG tg, Value x, int c, int o, int k, int stride, int pad, int groups, int dilation = 1)
    {
        var w = tg.RandW("w" + tg.Weights.Count, DataType.F32, 0.5f / MathF.Sqrt(c / groups * k * k), o, c / groups, k, k);
        var attrs = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }),
            ("dilations", new long[] { dilation, dilation }), ("groups", (long)groups));
        return tg.B.Emit1("Conv", [x, w, tg.RandW("b" + tg.Weights.Count, DataType.F32, 0.5f, o)], attrs);
    }

    /// <summary>
    /// The activations of a case: uniform in [-scale, scale), with <paramref name="spread"/> "ramp" multiplying channel c by
    /// 2^(c mod 64 / 4 - 8) (item exponents rise along each tap's channels and fall at the next tap), "zero" clearing every
    /// other 8-channel item and the first 16 channels, "wide" a random power of two in [2^-12, 2^12] per value.
    /// </summary>
    private static float[] Data(int n, int c, int hw, int seed, string spread, float scale)
    {
        var data = Rnd.F((long)n * c * hw * hw, seed, scale);
        var rng = new Random(seed + 1);
        for (int i = 0; i < data.Length; i++)
        {
            int channel = i / (hw * hw) % c;
            data[i] = spread switch
            {
                "ramp" => MathF.ScaleB(data[i], channel % 64 / 4 - 8),
                "zero" => channel < 16 || channel / 8 % 2 == 1 ? 0f : data[i],
                "wide" => MathF.ScaleB(data[i], rng.Next(-12, 13)),
                _ => data[i],
            };
        }

        return data;
    }

    private static void Check(string op, ComputeGraph g, IReadOnlyList<Step> steps, double atol, double rtol, string what)
    {
        ICompiledSegment? segment = null;
        Diff.Check(op, g, steps, atol: atol, rtol: rtol, maxTokens: 2, precision: MatrixPrecision.Fast, what: what, inspect: m =>
        {
            segment = m.Segments[0];
            ConvChannelsLastTests.SetProfile(segment);
        });
        var features = Gpu.Device!.Info.Features;
        if (features.Contains(DeviceFeatures.MatrixF16) && features.Contains(DeviceFeatures.Float16) && segment is not null
            && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            Assert.True(names.Any(n => n.Contains("scaled-f16 channels-last", StringComparison.Ordinal)), $"no scaled conv_cl among: {string.Join("; ", names)}");
        }
    }

    [Theory]
    [InlineData(64, 20, 96, 3, 1, 1, 1, 1, "none", 1f)]       // partial channel and pixel tiles, split-K
    [InlineData(64, 64, 64, 3, 1, 1, 1, 1, "none", 1f)]       // 128-pixel tiles: four blocks per subgroup
    [InlineData(128, 24, 256, 1, 1, 0, 1, 1, "none", 1f)]     // 1x1, no padding, two 128-row tiles
    [InlineData(64, 17, 64, 3, 2, 1, 2, 1, "none", 1f)]       // groups of 32 channels, stride 2
    [InlineData(24, 30, 64, 5, 1, 2, 1, 1, "none", 1f)]       // 24 channels: k groups cross taps within a step
    [InlineData(64, 28, 128, 3, 1, 2, 1, 2, "none", 1f)]      // dilation 2
    [InlineData(256, 7, 128, 3, 1, 1, 1, 1, "none", 1f)]      // 49 pixels, less than one tile
    [InlineData(384, 40, 128, 3, 1, 0, 1, 1, "none", 1f)]     // no padding, long K
    [InlineData(32, 20, 64, 1, 1, 0, 1, 1, "none", 1f)]       // K 32: 32-value steps (64 from 64-value reductions)
    [InlineData(64, 20, 96, 3, 1, 1, 1, 1, "none", 1e6f)]     // beyond f16's range
    [InlineData(64, 20, 96, 3, 1, 1, 1, 1, "none", 1e-6f)]    // below f16's normal range
    [InlineData(128, 24, 128, 3, 1, 1, 1, 1, "ramp", 1f)]     // the block scale moves along K
    [InlineData(64, 64, 64, 3, 1, 1, 1, 1, "zero", 1f)]       // all-zero items and leading all-zero steps
    [InlineData(64, 16, 64, 3, 1, 1, 1, 1, "wide", 1f)]       // magnitudes spread over 24 binades
    public void MatchesF32(int c, int hw, int o, int k, int stride, int pad, int groups, int dilation, string spread, float scale)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        tg.B.Output("y", Conv(tg, x, c, o, k, stride, pad, groups, dilation));
        int[] batches = [1, 2];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Data(n, c, hw, 110 + i, spread, scale)))).ToArray();
        // TF32-class error: ~1e-3 of the summed term magnitudes (the "wide" terms reach 2^12).
        double magnitude = spread switch { "ramp" => 256, "wide" => 4096, _ => 1 } * scale;
        Check("Conv.channels-last.scaled", tg.B.Build(), steps, 2e-3 * magnitude, 1e-3,
            $"C={c} {hw}x{hw} O={o} k{k} s{stride} p{pad} g{groups} d{dilation} {spread} x{scale}");
    }

    /// <summary>A residual add and ReLU fused into the scaled convolution's store (the bottleneck blocks of ResNets).</summary>
    [Fact]
    public void FusedResidual()
    {
        const int c = 64;
        const int hw = 18;
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        var r = tg.InF("r", TG.T, 128, hw, hw);
        tg.B.Output("y", tg.B.Unary("Relu", tg.B.Add(Conv(tg, x, c, 128, 1, 1, 0, 1), r)));
        var step = new Step(1, 0, (x, Data(1, c, hw, 120, "ramp", 1f)), (r, Rnd.F(128L * hw * hw, 121)));
        Check("Conv.channels-last.scaled.residual", tg.B.Build(), [step], 1e-2 * 256, 5e-3, "residual");
    }
}
