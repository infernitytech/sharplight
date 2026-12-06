using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The depthwise conv's fused activation store with the shared clips (#1941): <see cref="IFloatLanes{TSelf}.Clip{TClip}"/> at every lane width,
/// and <see cref="ChannelsLastDepthwiseOp"/> end to end (512- / 256-bit channel blocks, the scalar channel tail, the 4-pixel interior and the
/// edge pixels) store bit for bit what the scalar <c>Math.Min(Math.Max(acc, lo), hi)</c> gives for ±0, NaN payloads, infinities and subnormals
/// as accumulators and every signed-zero / infinite / NaN bound pair; mutants (operands swapped, the <c>+ 0</c> of lo = +0 dropped, no clip) are caught.
/// </summary>
public unsafe class DepthwiseClipTests
{
    private const int C = 27;
    private const int H = 4;
    private const int W = 6;

    [Fact]
    public void FloatLanesClipMatchesScalar()
    {
        var k = VectorClipTests.SpecialValues();
        foreach (var (lo, hi) in VectorClipTests.Bounds)
        {
            foreach (bool native in new[] { true, false })
            {
                var kind = VectorClip.Choose(lo, hi, native);
                Assert.Null(LanesMismatch(kind, k, lo, hi));
            }
        }
    }

    [Fact]
    public void FloatLanesMutantClipsAreCaught()
    {
        Assert.SkipUnless(Sse.IsSupported, "the native clip is the IEEE one without SSE");
        var k = VectorClipTests.SpecialValues();
        Assert.NotNull(LanesMismatchOf<VectorClipTests.SwappedClip>(k, -1f, 1f));
        Assert.NotNull(LanesMismatchOf<NativeClip>(k, 0f, 6f));
        Assert.NotNull(LanesMismatchOf<NativeClip>(k, -128f, -0f));
        Assert.NotNull(LanesMismatchOf<NoClip>(k, -1f, 1f));
    }

    /// <summary>
    /// Depthwise 1x1 conv with weight 1 and bias -0, so every accumulator is the input value itself (x · 1 + -0 = x for ±0 and NaN payloads),
    /// under Clip [lo, hi] for every bound pair with the chosen clip (native and IEEE), Relu, and no activation.
    /// </summary>
    [Fact]
    public void DepthwiseStoreClipsLikeScalar()
    {
        foreach (var (lo, hi) in VectorClipTests.Bounds)
        {
            foreach (bool native in new[] { true, false })
            {
                var kind = VectorClip.Choose(lo, hi, native);
                var epilogue = new OutputEpilogue { Activation = UnaryKind.Clip, Scale = lo, Bias = hi };
                AssertDepthwise(epilogue, kind, lo, hi, $"Clip {kind} [{lo}, {hi}]");
            }
        }

        AssertDepthwise(new OutputEpilogue { Activation = UnaryKind.Relu }, VectorClip.Choose(0f, float.PositiveInfinity), 0f, float.PositiveInfinity, "Relu");
        AssertDepthwise(null, VectorClip.Choose(float.NegativeInfinity, float.PositiveInfinity), float.NegativeInfinity, float.PositiveInfinity, "none");
        AssertDepthwise(null, ClipKind.Ieee, float.NegativeInfinity, float.PositiveInfinity, "none IEEE");
    }

    [Fact]
    public void DepthwiseMutantClipsAreCaught()
    {
        Assert.SkipUnless(Sse.IsSupported && (CpuIsa.Use128 || CpuIsa.Use256), "the native clip is the IEEE one without SSE; the scalar tier stores through Math.Min / Max");
        var (x, y) = RunDepthwise(new OutputEpilogue { Activation = UnaryKind.Clip, Scale = 0f, Bias = 6f }, ClipKind.Native);
        Assert.Contains(Enumerable.Range(0, x.Length), i => Bits(Math.Min(Math.Max(x[i], 0f), 6f)) != Bits(y[i]));
        (x, y) = RunDepthwise(new OutputEpilogue { Activation = UnaryKind.Clip, Scale = -1f, Bias = 1f }, ClipKind.Unbounded);
        Assert.Contains(Enumerable.Range(0, x.Length), i => Bits(Math.Min(Math.Max(x[i], -1f), 1f)) != Bits(y[i]));
    }

    /// <summary>
    /// In-cache throughput (#1941): a MobileNetV2-like depthwise 3x3 (stride 1, pad 1) with Relu6, IEEE vs native clip, and without activation,
    /// IEEE vs none; best of 7 runs of 200 calls each after a warm-up pass (run with SHARPLIGHT_CPU_THREADS=1 pinned to one core; the machine is shared, so compare minima).
    /// </summary>
    [Fact]
    public void InCacheBench()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        // Two passes, the first only warms up (tiered JIT of every instantiation), printing the second.
        for (int pass = 0; pass < 2; pass++)
        {
            Bench(print: pass == 1);
        }
    }

    private static void Bench(bool print)
    {
        foreach (var (c, hw) in new[] { (96, 14), (144, 28), (384, 7), (960, 7) })
        {
            foreach (var (label, epilogue, kinds) in new (string, OutputEpilogue?, ClipKind[])[]
            {
                ("Relu6", new OutputEpilogue { Activation = UnaryKind.Clip, Scale = 0f, Bias = 6f }, [ClipKind.Ieee, ClipKind.NativeZero]),
                ("none ", null, [ClipKind.Ieee, ClipKind.Unbounded]),
            })
            {
                var line = $"c{c} {hw}x{hw} k3 {label}:";
                foreach (var kind in kinds)
                {
                    double best = BenchDepthwise(c, hw, epilogue, kind);
                    line += $"  {kind} {best * 1e6:F2} us";
                }

                if (print)
                {
                    TestContext.Current.SendDiagnosticMessage(line);
                    Console.WriteLine(line);
                }
            }
        }
    }

    private static void AssertDepthwise(OutputEpilogue? epilogue, ClipKind kind, float lo, float hi, string what)
    {
        var (x, y) = RunDepthwise(epilogue, kind);
        for (int i = 0; i < x.Length; i++)
        {
            float e = Math.Min(Math.Max(x[i], lo), hi);
            if (Bits(e) != Bits(y[i]))
            {
                Assert.Fail($"{what}: channel {i % C} acc={x[i]:R} (0x{Bits(x[i]):X8}) gives 0x{Bits(y[i]):X8}, scalar 0x{Bits(e):X8}");
            }
        }
    }

    /// <summary>Runs the 1x1 depthwise identity conv (weight 1, bias -0) over the special values; returns input and output (channels-last, dense).</summary>
    private static (float[] X, float[] Y) RunDepthwise(OutputEpilogue? epilogue, ClipKind kind)
    {
        var special = VectorClipTests.SpecialValues();
        var x = new float[H * W * C];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = special[i % special.Length];
        }

        var y = new float[x.Length];
        var w = Enumerable.Repeat(1f, C).ToArray();
        var bias = Enumerable.Repeat(-0f, C).ToArray();
        fixed (float* px = x, py = y, pw = w, pb = bias)
        {
            var op = new ChannelsLastDepthwiseOp(Rank4(px, C, H, W), pw, 1, 1, Vector(pb, C), Rank4(py, C, H, W), [1, 1], [0, 0, 0, 0], [1, 1], epilogue, kind);
            try
            {
                op.Run(new RunParameters());
            }
            finally
            {
                op.Dispose();
            }
        }

        return (x, y);
    }

    private static double BenchDepthwise(int c, int hw, OutputEpilogue? epilogue, ClipKind kind)
    {
        var rng = new Random(1941);
        var x = new float[hw * hw * c];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (rng.NextSingle() - 0.5f) * 8f;
        }

        var y = new float[x.Length];
        var w = new float[c * 9];
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = rng.NextSingle() - 0.5f;
        }

        var bias = new float[c];
        double best = double.MaxValue;
        fixed (float* px = x, py = y, pw = w, pb = bias)
        {
            var op = new ChannelsLastDepthwiseOp(Rank4(px, c, hw, hw), pw, 3, 3, Vector(pb, c), Rank4(py, c, hw, hw), [1, 1], [1, 1, 1, 1], [1, 1], epilogue, kind);
            try
            {
                var p = new RunParameters();
                for (int i = 0; i < 50; i++)
                {
                    op.Run(p);
                }

                for (int rep = 0; rep < 7; rep++)
                {
                    var sw = Stopwatch.StartNew();
                    for (int i = 0; i < 200; i++)
                    {
                        op.Run(p);
                    }

                    best = Math.Min(best, sw.Elapsed.TotalSeconds / 200);
                }
            }
            finally
            {
                op.Dispose();
            }
        }

        return best;
    }

    private static TRef Rank4(float* p, int c, int h, int w)
    {
        long[] dims = [1, c, h, w];
        return new TRef { Type = DataType.F32, Dims = dims, Strides = ChannelsLast.Strides(dims), Buf = new Buf(), P = (byte*)p };
    }

    private static TRef Vector(float* p, int n) => new() { Type = DataType.F32, Dims = [n], Strides = [1], Buf = new Buf(), P = (byte*)p };

    private static string? LanesMismatch(ClipKind kind, float[] k, float lo, float hi) => kind switch
    {
        ClipKind.Unbounded => LanesMismatchOf<NoClip>(k, lo, hi),
        ClipKind.Native => LanesMismatchOf<NativeClip>(k, lo, hi),
        ClipKind.NativeZero => LanesMismatchOf<NativeZeroClip>(k, lo, hi),
        _ => LanesMismatchOf<IeeeClip>(k, lo, hi),
    };

    /// <summary>The first value where <see cref="IFloatLanes{TSelf}.Clip{TClip}"/> differs from the scalar clip at any lane type, or null.</summary>
    private static string? LanesMismatchOf<TClip>(float[] k, float lo, float hi)
        where TClip : struct, IVectorClip
        => LanesMismatchOf<FloatLanes512, TClip>(k, lo, hi) ?? LanesMismatchOf<FloatLanes256, TClip>(k, lo, hi) ?? LanesMismatchOf<FloatLanes128x2, TClip>(k, lo, hi);

    private static string? LanesMismatchOf<TL, TClip>(float[] k, float lo, float hi)
        where TL : struct, IFloatLanes<TL>
        where TClip : struct, IVectorClip
    {
        var got = new float[k.Length];
        fixed (float* pk = k, pg = got)
        {
            var vlo = TL.Broadcast(lo);
            var vhi = TL.Broadcast(hi);
            for (int i = 0; i + TL.Count <= k.Length; i += TL.Count)
            {
                TL.Store(TL.Clip<TClip>(TL.Load(pk + i), vlo, vhi), pg + i);
            }
        }

        for (int i = 0; i < k.Length; i++)
        {
            float e = Math.Min(Math.Max(k[i], lo), hi);
            if (Bits(e) != Bits(got[i]))
            {
                return $"{typeof(TL).Name}.Clip<{typeof(TClip).Name}>: k={k[i]:R} (0x{Bits(k[i]):X8}) [{lo}, {hi}] gives 0x{Bits(got[i]):X8}, scalar 0x{Bits(e):X8}";
            }
        }

        return null;
    }

    private static int Bits(float v) => BitConverter.SingleToInt32Bits(v);
}
