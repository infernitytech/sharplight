using Sharplight.Graph;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The f32 products #1796 moved onto Apple's Accelerate (<see cref="AppleBlas"/>) give the NEON path's results bit for bit:
/// <see cref="BatchMatMulOp"/> (transposed and broadcast operands, power-of-two alpha), <see cref="ChannelsLastConvOp"/> (im2col rows,
/// kernel-row runs of the stem, 1x1 in place, residual / activation epilogue), <see cref="ConvOp"/> (NCHW, grouped, 1x1, strided 1x1) and
/// <see cref="Conv1dOp"/> (gathered and in-place blocks, bias, input activation). Each case compiles once with the Accelerate path and once
/// without, with <see cref="AppleBlas.Pays"/> forced on so that small shapes are checked too. Skipped where the path is off. In the non-parallel collection because it sets the ops' <c>AccelerateAllowed</c> switches.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class AcceleratedProductsTests
{
    private static float[] Twice(Func<float[]> run, Action<bool> allow, bool expectAccelerate = true)
    {
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        AppleBlas.AlwaysPays = true;
        try
        {
            allow(false);
            float[] neon;
            try
            {
                neon = run();
            }
            finally
            {
                allow(true);
            }

            long calls = AppleBlas.Calls;
            var accelerate = run();
            if (expectAccelerate)
            {
                // Only this direction: test classes outside the collection may call Accelerate at the same time.
                Assert.True(AppleBlas.Calls > calls, "the product did not take Accelerate");
            }

            Assert.Equal(neon, accelerate);
            return accelerate;
        }
        finally
        {
            AppleBlas.AlwaysPays = false;
        }
    }

    [Theory]
    [InlineData(new long[] { 2, 3, 70, 300 }, new long[] { 2, 3, 300, 75 }, false, false, 1f)]
    [InlineData(new long[] { 2, 70, 300 }, new long[] { 2, 75, 300 }, false, true, 0.5f)]
    [InlineData(new long[] { 2, 300, 70 }, new long[] { 2, 300, 75 }, true, false, 1f)]
    [InlineData(new long[] { 2, 300, 70 }, new long[] { 2, 75, 300 }, true, true, 2f)]
    [InlineData(new long[] { 4, 1, 40, 64 }, new long[] { 1, 3, 64, 50 }, false, false, 1f)]
    [InlineData(new long[] { 1, 197, 768 }, new long[] { 768, 200 }, false, false, 1f)]
    [InlineData(new long[] { 2, 12, 197, 64 }, new long[] { 2, 12, 64, 197 }, false, false, 0.125f)]
    [InlineData(new long[] { 2, 50, 64 }, new long[] { 2, 64, 70 }, false, false, 0.37f)]   // alpha not a power of two: stays on NEON
    public void BatchMatMul_is_bit_identical(long[] ad, long[] bd, bool ta, bool tb, float alpha)
    {
        var a = Kit.Rand((int)SRef.Prod(ad), 51);
        var b = Kit.Rand((int)SRef.Prod(bd), 52);
        float[] Run()
        {
            var tg = new TestGraph();
            var ain = tg.InF("a", SpatialKit.D(ad));
            var bin = tg.InF("b", SpatialKit.D(bd));
            tg.B.Output("y", tg.B.Emit1("BatchMatMul", [ain, bin], Attributes.From(("trans_a", ta), ("trans_b", tb), ("alpha", alpha))));
            using var m = Kit.Compile(tg.B.Build());
            Kit.Set(m, ain, a);
            Kit.Set(m, bin, b);
            var p = Kit.P(1);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        var y = Twice(Run, v => BatchMatMulOp.AccelerateAllowed = v, alpha != 0.37f);
        Kit.AssertClose(SRef.Bmm(a, ad, b, bd, ta, tb, alpha, out _), y, 1e-4, 1e-4);
    }

    /// <summary>
    /// Channels-last convs (NHWC input permuted to NCHW): taps gathered per pixel, the few-channel stem on its padded copy, 1x1 convs read in
    /// place, strided 1x1; each followed by a residual Add and a Relu the conv absorbs.
    /// </summary>
    [Theory]
    [InlineData(3, 33, 31, 16, 7, 2, 3)]
    [InlineData(20, 11, 13, 40, 3, 1, 1)]
    [InlineData(24, 14, 15, 70, 3, 2, 1)]
    [InlineData(64, 7, 9, 20, 1, 1, 0)]
    [InlineData(32, 9, 9, 64, 1, 2, 0)]
    [InlineData(300, 6, 7, 70, 3, 1, 1)]
    public void Channels_last_conv_is_bit_identical(int c, int h, int w, int o, int k, int stride, int pad)
    {
        const int N = 2;
        var wt = Kit.Rand(o * c * k * k, 11, 0.5f);
        var x = Kit.Rand(N * h * w * c, 12);
        var bias = Kit.Rand(o, 13);
        int ho = (h + 2 * pad - k) / stride + 1;
        int wo = (w + 2 * pad - k) / stride + 1;
        var r = Kit.Rand(N * o * ho * wo, 14);
        float[] Run()
        {
            var tg = new TestGraph();
            var xin = tg.InF("x", TestGraph.T, h, w, c);
            var rin = tg.InF("r", TestGraph.T, ho, wo, o);
            var conv = tg.B.Emit1("Conv", [tg.B.Permute(xin, 0, 3, 1, 2), tg.WF("w", wt, o, c, k, k), tg.WF("b", bias, o)], Attributes.From(
                ("groups", 1L), ("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }), ("dilations", new long[] { 1, 1 })));
            tg.B.Output("y", tg.B.Unary("Relu", tg.B.Add(conv, tg.B.Permute(rin, 0, 3, 1, 2))));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: N);
            Kit.Set(m, xin, x);
            Kit.Set(m, rin, r);
            var p = Kit.P(N);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        Twice(Run, v => ChannelsLastConvOp.AccelerateAllowed = v);
    }

    /// <summary>Convs with few outputs or little work per output stay on the NEON tiles, which beat two Accelerate calls there (<see cref="AppleBlas.Pays"/>; YOLO26n's stem, 1x1 64 -> 64, a 3x3 64 -> 64).</summary>
    [Fact]
    public void Narrow_convs_stay_on_neon()
    {
        Assert.False(AppleBlas.Pays(27 * 9, 16));
        Assert.False(AppleBlas.Pays(64, 64));
        Assert.True(AppleBlas.Pays(64 * 9, 64));
    }

    /// <summary>NCHW convs: im2col columns gathered per image and group (tap-major K for stride 1), grouped, 1x1 in place and strided 1x1, with a Relu.</summary>
    [Theory]
    [InlineData(8, 17, 19, 24, 3, 1, 1, 1)]
    [InlineData(8, 17, 19, 12, 3, 2, 1, 2, false)]   // 6 outputs per group: below AppleBlas.InOrder, stays on NEON
    [InlineData(32, 17, 19, 64, 3, 2, 1, 2)]
    [InlineData(32, 12, 12, 48, 1, 1, 0, 1)]
    [InlineData(32, 21, 21, 48, 1, 2, 0, 1)]
    [InlineData(300, 9, 10, 80, 3, 1, 1, 4)]
    public void Nchw_conv_is_bit_identical(int c, int h, int w, int o, int k, int stride, int pad, int groups, bool expectAccelerate = true)
    {
        const int N = 2;
        var wt = Kit.Rand(o * (c / groups) * k * k, 21, 0.5f);
        var x = Kit.Rand(N * c * h * w, 22);
        var bias = Kit.Rand(o, 23);
        float[] Run()
        {
            var tg = new TestGraph();
            var xin = tg.InF("x", SpatialKit.DSym(c, h, w));
            var conv = tg.B.Emit1("Conv", [xin, tg.WF("w", wt, o, c / groups, k, k), tg.WF("b", bias, o)], Attributes.From(
                ("groups", (long)groups), ("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }), ("dilations", new long[] { 1, 1 })));
            tg.B.Output("y", tg.B.Unary("Relu", conv));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: N);
            Kit.Set(m, xin, x);
            var p = Kit.P(N);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        Twice(Run, v => ConvOp.AccelerateAllowed = v, expectAccelerate);
    }

    /// <summary>Conv1d's im2col GEMM: gathered blocks (padding, overlapping taps, dilation), in-place blocks (stride = taps), several blocks, an Elu epilogue.</summary>
    [Theory]
    [InlineData(200, 64, 48, 3, 1, 1, 1, 1)]
    [InlineData(1100, 300, 37, 7, 2, 3, 9, 9)]
    [InlineData(300, 40, 64, 4, 4, 1, 0, 0)]
    [InlineData(5000, 256, 32, 2, 2, 1, 0, 0)]
    public void Conv1d_is_bit_identical(int time, int channels, int outputs, int taps, int stride, int dilation, int padLeft, int padRight)
    {
        var weights = Kit.Rand(outputs * channels * taps, 3);
        var biases = Kit.Rand(outputs, 4);
        var input = Kit.Rand(time * channels, 5);
        float[] Run()
        {
            var tg = new TestGraph();
            var x = tg.InF("x", TestGraph.T, channels);
            var attributes = Attributes.From(("stride", (long)stride), ("pad_left", (long)padLeft), ("pad_right", (long)padRight), ("dilation", (long)dilation),
                ("groups", 1L), ("pad_mode", "zeros"));
            var y = tg.B.Emit1("Conv1d", [x, tg.WF("w", weights, outputs, channels, taps), tg.WF("b", biases, outputs)], attributes);
            tg.B.Output("y", tg.B.Unary("Elu", y));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: 8192);
            Kit.Set(m, x, input);
            var p = Kit.P(time);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        Twice(Run, v => Conv1dOp.AccelerateAllowed = v);
    }

    /// <summary>
    /// Timing of the moved products, NEON vs Accelerate (run with SHARPLIGHT_BENCH=1; benchmarks/1796.md): the score / value products of
    /// unfused attention (ViT-B/16 batch 8: 96 heads of 197 x 64 x 197 and 197 x 197 x 64) and the two convs of Whisper base's encoder stem
    /// (3,000 frames, 80 -> 512 and 512 -> 512 stride 2, kernel 3).
    /// </summary>
    [Fact]
    public void Bench()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1" && AppleBlas.Enabled, "SHARPLIGHT_BENCH=1 on a Mac with Accelerate");
        foreach (var (name, ad, bd) in new[]
        {
            ("bmm scores 8x12x197x64 . 64x197", new long[] { 8, 12, 197, 64 }, new long[] { 8, 12, 64, 197 }),
            ("bmm values 8x12x197x197 . 197x64", new long[] { 8, 12, 197, 197 }, new long[] { 8, 12, 197, 64 }),
            ("bmm 1x12x1024x64 . 64x1024", new long[] { 1, 12, 1024, 64 }, new long[] { 1, 12, 64, 1024 }),
        })
        {
            var a = Kit.Rand((int)SRef.Prod(ad), 1);
            var b = Kit.Rand((int)SRef.Prod(bd), 2);
            double Time(bool accelerate)
            {
                BatchMatMulOp.AccelerateAllowed = accelerate;
                try
                {
                    var tg = new TestGraph();
                    var ain = tg.InF("a", SpatialKit.D(ad));
                    var bin = tg.InF("b", SpatialKit.D(bd));
                    tg.B.Output("y", tg.B.Emit1("BatchMatMul", [ain, bin], Attributes.From(("trans_a", false), ("trans_b", false), ("alpha", 1f))));
                    using var m = Kit.Compile(tg.B.Build());
                    Kit.Set(m, ain, a);
                    Kit.Set(m, bin, b);
                    return MinMs(() => m.Run(Kit.P(1)));
                }
                finally
                {
                    BatchMatMulOp.AccelerateAllowed = true;
                }
            }

            Console.Error.WriteLine($"{name}: NEON {Time(false):F3} ms, Accelerate {Time(true):F3} ms");
        }

        foreach (var (name, time, channels, outputs, stride) in new[] { ("conv1d 3000x80 -> 512 k3", 3000, 80, 512, 1), ("conv1d 3000x512 -> 512 k3 s2", 3000, 512, 512, 2) })
        {
            var weights = Kit.Rand(outputs * channels * 3, 3);
            var biases = Kit.Rand(outputs, 4);
            var input = Kit.Rand(time * channels, 5);
            double Time(bool accelerate)
            {
                Conv1dOp.AccelerateAllowed = accelerate;
                try
                {
                    var tg = new TestGraph();
                    var x = tg.InF("x", TestGraph.T, channels);
                    var attributes = Attributes.From(("stride", (long)stride), ("pad_left", 1L), ("pad_right", 1L), ("dilation", 1L), ("groups", 1L), ("pad_mode", "zeros"));
                    var y = tg.B.Emit1("Conv1d", [x, tg.WF("w", weights, outputs, channels, 3), tg.WF("b", biases, outputs)], attributes);
                    tg.B.Output("y", tg.B.Unary("Gelu", y));
                    using var m = Kit.Compile(tg.B.Build(), maxTokens: 4096);
                    Kit.Set(m, x, input);
                    return MinMs(() => m.Run(Kit.P(time)));
                }
                finally
                {
                    Conv1dOp.AccelerateAllowed = true;
                }
            }

            Console.Error.WriteLine($"{name}: NEON {Time(false):F3} ms, Accelerate {Time(true):F3} ms");
        }
    }

    /// <summary>NCHW convs (grouped, so they stay off the channels-last path), NEON vs Accelerate (run with SHARPLIGHT_BENCH=1).</summary>
    [Fact]
    public void Bench_nchw_conv()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1" && AppleBlas.Enabled, "SHARPLIGHT_BENCH=1 on a Mac with Accelerate");
        foreach (var (name, c, hw, o, k, stride, groups) in new[]
        {
            ("conv 2x128x56x56 -> 128 k3 g2", 128, 56, 128, 3, 1, 2),
            ("conv 2x256x28x28 -> 512 k1 g2", 256, 28, 512, 1, 1, 2),
            ("conv 2x64x112x112 -> 128 k3 s2 g2", 64, 112, 128, 3, 2, 2),
        })
        {
            const int N = 2;
            var wt = Kit.Rand(o * (c / groups) * k * k, 21, 0.5f);
            var x = Kit.Rand(N * c * hw * hw, 22);
            var bias = Kit.Rand(o, 23);
            double Time(bool accelerate)
            {
                ConvOp.AccelerateAllowed = accelerate;
                try
                {
                    var tg = new TestGraph();
                    var xin = tg.InF("x", SpatialKit.DSym(c, hw, hw));
                    int pad = k / 2;
                    var conv = tg.B.Emit1("Conv", [xin, tg.WF("w", wt, o, c / groups, k, k), tg.WF("b", bias, o)], Attributes.From(
                        ("groups", (long)groups), ("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }), ("dilations", new long[] { 1, 1 })));
                    tg.B.Output("y", tg.B.Unary("Relu", conv));
                    using var m = Kit.Compile(tg.B.Build(), maxTokens: N);
                    Kit.Set(m, xin, x);
                    return MinMs(() => m.Run(Kit.P(N)));
                }
                finally
                {
                    ConvOp.AccelerateAllowed = true;
                }
            }

            Console.Error.WriteLine($"{name}: NEON {Time(false):F3} ms, Accelerate {Time(true):F3} ms");
        }
    }

    private static double MinMs(Action run)
    {
        run();
        double best = double.MaxValue;
        for (int i = 0; i < 30; i++)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            run();
            best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
        }

        return best;
    }
}
