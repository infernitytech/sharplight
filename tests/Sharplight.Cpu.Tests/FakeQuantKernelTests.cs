namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="FakeQuantKernel"/>'s reciprocal path (#1928: <c>round(x · (1 / s))</c>, the division only for vectors with a lane near a
/// rounding tie) stores bit for bit what the true division does (<c>reciprocal: false</c>) and what the scalar
/// <c>clip(round(x / s), lo, hi)[ · d]</c> gives: random values, exact ties <c>(k + 1/2) · s</c> and their neighbours by a few ulps, huge,
/// tiny, subnormal and non-finite values, scales at and outside the [2^-100, 2^100] limits, several clip ranges (signed zero bounds too), with and without the
/// dequantizing product. Arrays have odd lengths, so the vector body and the scalar tail both run.
/// </summary>
public unsafe class FakeQuantKernelTests
{
    private static readonly (float Lo, float Hi)[] s_bounds =
    [
        (-128f, 127f), (0f, 127f), (0f, 255f), (-8f, 7f), (-3.7f, 2.2f), (-1e30f, 1e30f),
        (float.NegativeInfinity, float.PositiveInfinity), (5f, -5f), (-0f, 127f), (-128f, 0f), (-128f, -0f), (0f, 0f), (-32768f, 32767f),
        (-600000f, 600000f), (2.5f, 3.5f),
    ];

    private static readonly float[] s_scales =
    [
        0.0173f, 0.1f, 1f, 0.5f, 3f / 1024f, 0.0078125f, 7f, 1.2345678e-3f, 9.87654e2f, 0.333333343f, -0.05f, -1f,
        MathF.ScaleB(1f, -100), MathF.ScaleB(1f, 100), MathF.ScaleB(1.7f, -100), MathF.ScaleB(1.3f, 99), MathF.ScaleB(1.5f, -101),
        MathF.ScaleB(1f, 101), MathF.ScaleB(1f, -110), MathF.ScaleB(1f, 120), 1e-40f, float.Epsilon, 0f, -0f,
        float.PositiveInfinity, float.NaN, float.MaxValue,
    ];

    /// <summary>The reciprocal path runs for the clip ranges of int8 / uint8 / int16 codes and the usual scales, and is off where the proof does not hold.</summary>
    [Fact]
    public void PlanCoversTheQuantizationRanges()
    {
        foreach (var (lo, hi) in new[] { (-128f, 127f), (0f, 127f), (0f, 255f), (-8f, 7f), (-32768f, 32767f), (-128f, -0f), (5f, -5f) })
        {
            Assert.True(FakeQuantKernel.Plan(0.0173f, lo, hi, out var plan), $"[{lo}, {hi}]");
            Assert.True(plan.H >= 0.25f && plan.H < 0.5f && plan.Thi > Math.Max(lo, hi) + 1 && plan.Tlo < Math.Min(lo, hi) - 1, plan.ToString());
        }

        Assert.True(FakeQuantKernel.Plan(MathF.ScaleB(1f, -100), -128f, 127f, out _));
        Assert.True(FakeQuantKernel.Plan(-MathF.ScaleB(1f, 100), -128f, 127f, out _));
        Assert.False(FakeQuantKernel.Plan(MathF.ScaleB(1f, -101), -128f, 127f, out _));
        Assert.False(FakeQuantKernel.Plan(MathF.ScaleB(1f, 101), -128f, 127f, out _));
        Assert.False(FakeQuantKernel.Plan(0f, -128f, 127f, out _));
        Assert.False(FakeQuantKernel.Plan(float.NaN, -128f, 127f, out _));
        Assert.False(FakeQuantKernel.Plan(0.1f, -0f, 127f, out _));
        Assert.False(FakeQuantKernel.Plan(0.1f, -128f, 0f, out _));
        Assert.False(FakeQuantKernel.Plan(0.1f, float.NegativeInfinity, float.PositiveInfinity, out _));
        Assert.False(FakeQuantKernel.Plan(0.1f, -600000f, 600000f, out _));
        Assert.False(FakeQuantKernel.Plan(0.1f, float.NaN, 127f, out _));
    }

    [Fact]
    public void ReciprocalMatchesDivisionOnSpecialValues()
    {
        var rng = new Random(1928);
        foreach (float s in s_scales)
        {
            var x = SpecialValues(s, rng);
            foreach (var (lo, hi) in s_bounds)
            {
                Check(x, s, 0.0173f, lo, hi);
            }
        }
    }

    [Fact]
    public void ReciprocalMatchesDivisionOnRandomScales()
    {
        var rng = new Random(71);
        for (int t = 0; t < 400; t++)
        {
            float s = MathF.ScaleB(1f + rng.NextSingle(), rng.Next(-104, 104)) * (rng.Next(8) == 0 ? -1 : 1);
            var x = SpecialValues(s, rng);
            var (lo, hi) = s_bounds[t % s_bounds.Length];
            Check(x, s, s, lo, hi);
        }
    }

    /// <summary>The division loops clip natively (#1936) for the usual bounds and fall back to the IEEE operations only where x86 differs.</summary>
    [Fact]
    public void ChooseClipPicksTheNativeClipWhereItIsExact()
    {
        Assert.Equal(ClipKind.Native, VectorClip.Choose(-128f, 127f, native: true));
        Assert.Equal(ClipKind.Native, VectorClip.Choose(-0f, 127f, native: true));
        Assert.Equal(ClipKind.Native, VectorClip.Choose(-128f, 0f, native: true));
        Assert.Equal(ClipKind.Unbounded, VectorClip.Choose(float.NegativeInfinity, float.PositiveInfinity, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(-128f, 127f, native: false));
        Assert.Equal(ClipKind.NativeZero, VectorClip.Choose(0f, 127f, native: true));
        Assert.Equal(ClipKind.NativeZero, VectorClip.Choose(0f, 255f, native: true));
        Assert.Equal(ClipKind.NativeZero, VectorClip.Choose(0f, 0f, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(-128f, -0f, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(float.NaN, 127f, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(-128f, float.NaN, native: true));
    }

    /// <summary>
    /// The native clip of the division loops (#1936) stores bit for bit what the IEEE clip stores — NaN inputs (payload and sign) and every
    /// signed-zero bound pair included — on special values around every tie for each bound pair, also those where it falls back.
    /// </summary>
    [Fact]
    public void NativeClipMatchesIeeeClip()
    {
        var rng = new Random(1936);
        (float, float)[] extra =
        [
            (0f, -0f), (-0f, -0f), (-0f, 0f), (float.NaN, 127f), (-128f, float.NaN), (0f, float.PositiveInfinity), (-0f, float.PositiveInfinity),
            (float.NegativeInfinity, 0f), (float.NegativeInfinity, -0f), (1f, 0f), (0f, -3f),
        ];
        foreach (float s in new[] { 0.0173f, 0.1f, 1f, -0.05f, 1e-40f, 0f, -0f, float.PositiveInfinity, float.NaN })
        {
            var x = SpecialValues(s, rng);
            x[0] = BitConverter.Int32BitsToSingle(unchecked((int)0xFFC01234));
            x[1] = BitConverter.Int32BitsToSingle(0x7FC05678);
            foreach (var (lo, hi) in s_bounds.Concat(extra))
            {
                foreach (bool dequant in new[] { false, true })
                {
                    var native = new float[x.Length];
                    var ieee = new float[x.Length];
                    fixed (float* px = x, pn = native, pi = ieee)
                    {
                        FakeQuantKernel.Run(px, pn, x.Length, s, 0.0173f, dequant, lo, hi, reciprocal: false, VectorClip.Choose(lo, hi, native: true));
                        FakeQuantKernel.Run(px, pi, x.Length, s, 0.0173f, dequant, lo, hi, reciprocal: false, ClipKind.Ieee);
                    }

                    for (int i = 0; i < x.Length; i++)
                    {
                        if (BitConverter.SingleToInt32Bits(native[i]) != BitConverter.SingleToInt32Bits(ieee[i]))
                        {
                            Assert.Fail($"x={x[i]:R} s={s:R} lo={lo} hi={hi} dequant={dequant}: native {native[i]:R} (0x{BitConverter.SingleToInt32Bits(native[i]):X8}) vs IEEE {ieee[i]:R} (0x{BitConverter.SingleToInt32Bits(ieee[i]):X8})");
                        }

                        if (!float.IsNaN(x[i]))
                        {
                            float q = Math.Min(Math.Max(MathF.Round(x[i] / s, MidpointRounding.ToEven), lo), hi);
                            float e = dequant ? q * 0.0173f : q;
                            if (BitConverter.SingleToInt32Bits(native[i]) != BitConverter.SingleToInt32Bits(e) && !(float.IsNaN(e) && float.IsNaN(native[i])))
                            {
                                Assert.Fail($"x={x[i]:R} s={s:R} lo={lo} hi={hi} dequant={dequant}: kernel {native[i]:R} vs scalar {e:R}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// <summary>A stride over every float bit pattern whose quotient lies in (-140, 140) for one scale (about 8 M values per sign).</summary>
    [Theory]
    [InlineData(0.0173f)]
    [InlineData(0.1f)]
    [InlineData(3f / 1024f)]
    public void ReciprocalMatchesDivisionOverABitRange(float s)
    {
        int top = BitConverter.SingleToInt32Bits(140f * s);
        const int Stride = 131;
        int count = top / Stride + 1;
        var x = new float[2 * count + 5];
        for (int k = 0; k < count; k++)
        {
            float v = BitConverter.Int32BitsToSingle(k * Stride);
            x[2 * k] = v;
            x[2 * k + 1] = -v;
        }

        Check(x, s, s, -128f, 127f);
        Check(x, s, 1f, 0f, 255f);
    }

    /// <summary>
    /// In-cache throughput of the kernel as a conv epilogue sees it (#1928): 4096 values (16 KB, L1-resident) quantized in place 20000
    /// times, single thread, division with the IEEE / native clip (#1936) vs the reciprocal path, best of 5; values of a ResNet activation scale (|x / s| up to ~150, clips [-128, 127] and [0, 255]).
    /// </summary>
    [Fact]
    public void InCacheBench()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int N = 4096;
        const int Reps = 20000;
        const float S = 0.0173f;
        var rng = new Random(5);
        var x = new float[N];
        for (int i = 0; i < N; i++)
        {
            x[i] = (rng.NextSingle() - 0.5f) * 300f * S;
        }

        var y = new float[N];
        fixed (float* px = x, py = y)
        {
            foreach (var (lo, hi) in new[] { (-128f, 127f), (0f, 255f) })
            {
                foreach (bool dequant in new[] { false, true })
                {
                    for (int pass = 0; pass < 2; pass++)
                    {
                        foreach (var (reciprocal, nativeClip, name) in new[] { (false, false, "division, IEEE clip  "), (false, true, "division, native clip"), (true, true, "reciprocal           ") })
                        {
                            double best = double.MaxValue;
                            for (int round = 0; round < 5; round++)
                            {
                                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                                for (int r = 0; r < Reps; r++)
                                {
                                    FakeQuantKernel.Run(px, py, N, S, S, dequant, lo, hi, reciprocal, VectorClip.Choose(lo, hi, nativeClip));
                                }

                                best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                            }

                            Console.Error.WriteLine($"FakeQuant{(dequant ? "+Dequant" : "")} [{lo}, {hi}] {name} ({CpuIsa.Level}): {best * 1e9 / ((double)N * Reps):F3} ns / value");
                        }
                    }
                }
            }
        }
    }

    /// <summary>Values around every tie of the clip range and beyond it: (k + 1/2) · s rounded, ± up to 3 ulps, plus random fill.</summary>
    private static float[] SpecialValues(float s, Random rng)
    {
        var list = new List<float>();
        float a = MathF.Abs(s);
        if (float.IsFinite(a) && a > 0)
        {
            for (int k = -300; k <= 300; k++)
            {
                float tie = (k + 0.5f) * s;
                float exact = k * s;
                foreach (float c in new[] { tie, exact })
                {
                    float v = c;
                    list.Add(v);
                    float up = v;
                    float down = v;
                    for (int u = 0; u < 3; u++)
                    {
                        up = MathF.BitIncrement(up);
                        down = MathF.BitDecrement(down);
                        list.Add(up);
                        list.Add(down);
                    }
                }
            }

            for (int k = 0; k < 2000; k++)
            {
                list.Add((rng.NextSingle() - 0.5f) * 600f * s);
            }
        }

        float[] specials =
        [
            0f, -0f, float.Epsilon, -float.Epsilon, 1e-40f, -1e-40f, 1.17549435e-38f, 1e-30f, 1e-10f, 0.5f, -0.5f, 1.5f, 2.5f, -2.5f,
            1e10f, -1e10f, 1e30f, 3e38f, -3e38f, float.MaxValue, float.MinValue, float.PositiveInfinity, float.NegativeInfinity, float.NaN,
            8388608.5f, 16777215f, 16777216f, 4194304.5f,
        ];
        for (int r = 0; r < 4; r++)
        {
            list.AddRange(specials);
        }

        var x = list.ToArray();
        rng.Shuffle(x);
        return x;
    }

    private static void Check(float[] x, float s, float d, float lo, float hi)
    {
        foreach (bool dequant in new[] { false, true })
        {
            var fast = new float[x.Length];
            var divided = new float[x.Length];
            fixed (float* px = x, pf = fast, pd = divided)
            {
                FakeQuantKernel.Run(px, pf, x.Length, s, d, dequant, lo, hi, reciprocal: true, VectorClip.Choose(lo, hi, native: true));
                FakeQuantKernel.Run(px, pd, x.Length, s, d, dequant, lo, hi, reciprocal: false, VectorClip.Choose(lo, hi, native: true));
            }

            for (int i = 0; i < x.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(fast[i]) != BitConverter.SingleToInt32Bits(divided[i]))
                {
                    Assert.Fail($"x={x[i]:R} s={s:R} lo={lo} hi={hi} dequant={dequant}: reciprocal {fast[i]:R} vs division {divided[i]:R}");
                }

                if (!float.IsNaN(x[i]))
                {
                    float q = Math.Min(Math.Max(MathF.Round(x[i] / s, MidpointRounding.ToEven), lo), hi);
                    float e = dequant ? q * d : q;
                    if (BitConverter.SingleToInt32Bits(fast[i]) != BitConverter.SingleToInt32Bits(e) && !(float.IsNaN(e) && float.IsNaN(fast[i])))
                    {
                        Assert.Fail($"x={x[i]:R} s={s:R} lo={lo} hi={hi} dequant={dequant}: kernel {fast[i]:R} vs scalar {e:R}");
                    }
                }
            }
        }
    }
}
