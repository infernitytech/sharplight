using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The shared clips (#1936, #1939): every <see cref="IVectorClip"/> that <see cref="VectorClip.Choose(float, float, bool)"/> picks for a pair of
/// bounds stores bit for bit what the scalar <c>Math.Min(Math.Max(k, lo), hi)</c> gives — ±0, NaN payloads of both signs, infinities and
/// subnormals as k, every signed-zero / infinite / NaN bound pair — at every vector width, in the unary Clip / HardSigmoid / HardSwish loops and
/// in the channels-last conv micro-kernels' fused activation store. Mutants (operand order swapped, the <c>+ 0</c> of lo = +0 dropped) are caught.
/// </summary>
public unsafe class VectorClipTests
{
    private static readonly (float Lo, float Hi)[] s_bounds =
    [
        (0f, float.PositiveInfinity), (0f, 6f), (-1f, 1f), (-128f, 127f), (0f, 255f), (-3.7f, 2.2f), (float.NegativeInfinity, float.PositiveInfinity),
        (5f, -5f), (-0f, 127f), (-128f, 0f), (-128f, -0f), (0f, 0f), (0f, -0f), (-0f, -0f), (-0f, 0f), (float.NaN, 127f), (-128f, float.NaN),
        (float.NaN, float.NaN), (-0f, float.PositiveInfinity), (float.NegativeInfinity, 0f), (float.NegativeInfinity, -0f), (1f, 0f), (0f, -3f),
        (float.NegativeInfinity, 6f), (-6f, float.PositiveInfinity), (float.PositiveInfinity, float.NegativeInfinity), (1e-40f, 2e-40f),
    ];

    private static readonly string[] s_benchNames = ["Relu6 IEEE  ", "Relu6 native", "Clip IEEE   ", "Clip native ", "open IEEE   ", "open none   "];

    /// <summary>Choose picks the cheapest exact clip: none for (-∞, +∞), the native one with + 0 for lo = +0, IEEE for NaN bounds and hi = -0.</summary>
    [Fact]
    public void ChooseTable()
    {
        Assert.Equal(ClipKind.NativeZero, VectorClip.Choose(0f, float.PositiveInfinity, native: true));
        Assert.Equal(ClipKind.NativeZero, VectorClip.Choose(0f, 6f, native: true));
        Assert.Equal(ClipKind.Native, VectorClip.Choose(-0f, 6f, native: true));
        Assert.Equal(ClipKind.Native, VectorClip.Choose(float.NegativeInfinity, 6f, native: true));
        Assert.Equal(ClipKind.Unbounded, VectorClip.Choose(float.NegativeInfinity, float.PositiveInfinity, native: true));
        Assert.Equal(ClipKind.Native, VectorClip.Choose(float.PositiveInfinity, float.NegativeInfinity, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(0f, -0f, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(float.NegativeInfinity, -0f, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(float.NaN, float.PositiveInfinity, native: true));
        Assert.Equal(ClipKind.Ieee, VectorClip.Choose(float.NegativeInfinity, float.PositiveInfinity, native: false));
    }

    [Fact]
    public void ChosenClipMatchesScalarAtEveryWidth()
    {
        var k = SpecialValues();
        foreach (var (lo, hi) in s_bounds)
        {
            foreach (bool native in new[] { true, false })
            {
                var kind = VectorClip.Choose(lo, hi, native);
                Assert.Null(Mismatch(kind, k, lo, hi));
            }
        }
    }

    /// <summary>The checks above catch a swapped operand order (a NaN k then gives the bound) and a missing <c>+ 0</c> (lo = +0 lets -0 through).</summary>
    [Fact]
    public void MutantClipsAreCaught()
    {
        Assert.SkipUnless(Sse.IsSupported, "the native clip is the IEEE one without SSE");
        var k = SpecialValues();
        Assert.NotNull(MismatchOf<SwappedClip>(k, -1f, 1f));
        Assert.NotNull(MismatchOf<SwappedClip>(k, 0f, 6f));
        Assert.NotNull(MismatchOf<NativeClip>(k, 0f, 6f));
        Assert.NotNull(MismatchOf<NativeClip>(k, -128f, -0f));
        Assert.NotNull(MismatchOf<NativeZeroClip>(k, 0f, -0f));
        Assert.NotNull(MismatchOf<NativeClip>(k, float.NaN, 1f));
        Assert.NotNull(MismatchOf<NoClip>(k, -1f, 1f));
    }

    /// <summary>The unary Clip loop (<see cref="ClipLoops"/>) stores what the scalar clip and the IEEE loop store, for every chosen kind.</summary>
    [Fact]
    public void UnaryClipMatchesScalar()
    {
        var x = SpecialValues();
        var y = new float[x.Length];
        var ieee = new float[x.Length];
        foreach (var (lo, hi) in s_bounds)
        {
            fixed (float* px = x, py = y, pi = ieee)
            {
                long done = ClipLoops.Clip(px, py, x.Length, lo, hi, VectorClip.Choose(lo, hi, native: true));
                long doneIeee = ClipLoops.Clip(px, pi, x.Length, lo, hi, ClipKind.Ieee);
                Assert.Equal(done, doneIeee);
                Assert.True(done > 0 || !(CpuIsa.Use256 || CpuIsa.UseNeon)); // no x86 V128 loop (SHARPLIGHT_CPU_ISA=v128 / scalar): scalar tail only
                for (long i = 0; i < done; i++)
                {
                    AssertSame(Math.Min(Math.Max(x[i], lo), hi), py[i], $"Clip x={x[i]:R} [{lo}, {hi}]");
                    AssertSame(pi[i], py[i], $"Clip x={x[i]:R} [{lo}, {hi}] vs IEEE");
                }
            }
        }

        // A swapped-operand clip in the same loop is caught (NaN k gives lo).
        Assert.SkipUnless(Sse.IsSupported, "the native clip is the IEEE one without SSE");
        long mutated;
        fixed (float* px = x, py = y)
        {
            mutated = ClipLoopsMutant(px, py, x.Length, -1f, 1f);
        }

        Assert.Contains(Enumerable.Range(0, (int)mutated), i => Bits(Math.Min(Math.Max(x[i], -1f), 1f)) != Bits(y[i]));
    }

    /// <summary>HardSigmoid / HardSwish clip to [0, 1] natively with + 0; same bits as the IEEE clip (and -0 FMA results come out as +0).</summary>
    [Fact]
    public void HardSigmoidAndHardSwishMatchIeee()
    {
        var x = SpecialValues();
        var native = new float[x.Length];
        var ieee = new float[x.Length];
        foreach (var (a, b) in new[] { (0.2f, 0.5f), (1f / 6f, 0.5f), (-1f, 0f), (1f, -0f), (0f, -0f), (0f, 0f) })
        {
            fixed (float* px = x, pn = native, pi = ieee)
            {
                long done = ClipLoops.HardSigmoid(px, pn, x.Length, a, b, VectorClip.Choose(0f, 1f, native: true));
                Assert.Equal(done, ClipLoops.HardSigmoid(px, pi, x.Length, a, b, ClipKind.Ieee));
                for (long i = 0; i < done; i++)
                {
                    AssertSame(pi[i], pn[i], $"HardSigmoid x={x[i]:R} a={a} b={b}");
                    AssertSame(Math.Min(Math.Max(MathF.FusedMultiplyAdd(x[i], a, b), 0f), 1f), pn[i], $"HardSigmoid x={x[i]:R} a={a} b={b} vs scalar");
                }
            }
        }

        fixed (float* px = x, pn = native, pi = ieee)
        {
            long done = ClipLoops.HardSwish(px, pn, x.Length, VectorClip.Choose(0f, 1f, native: true));
            Assert.Equal(done, ClipLoops.HardSwish(px, pi, x.Length, ClipKind.Ieee));
            for (long i = 0; i < done; i++)
            {
                AssertSame(pi[i], pn[i], $"HardSwish x={x[i]:R}");
            }
        }
    }

    /// <summary>
    /// The channels-last conv micro-kernels (every one this CPU can run) clip their accumulators like the scalar clip with the chosen kind:
    /// the accumulators are preloaded with the special values (acc), and one product of +0 · -1 = -0 leaves each unchanged before the store.
    /// </summary>
    [Fact]
    public void ConvMicroKernelsClipLikeScalar()
    {
        int ran = 0;
        foreach (var kernel in Kernels())
        {
            ran++;
            foreach (var (lo, hi) in s_bounds)
            {
                foreach (bool native in new[] { true, false })
                {
                    var kind = VectorClip.Choose(lo, hi, native);
                    var (input, output) = RunKernel(kernel, kind, lo, hi);
                    for (int i = 0; i < input.Length; i++)
                    {
                        AssertSame(Math.Min(Math.Max(input[i], lo), hi), output[i], $"{kernel.Name} {kind} acc={input[i]:R} [{lo}, {hi}]");
                    }
                }
            }

            if (Sse.IsSupported)
            {
                var (inSwap, outSwap) = RunKernel(kernel, null, -1f, 1f);
                Assert.Contains(Enumerable.Range(0, inSwap.Length), i => Bits(Math.Min(Math.Max(inSwap[i], -1f), 1f)) != Bits(outSwap[i]));
                var (inZero, outZero) = RunKernel(kernel, ClipKind.Native, 0f, 6f);
                Assert.Contains(Enumerable.Range(0, inZero.Length), i => Bits(Math.Min(Math.Max(inZero[i], 0f), 6f)) != Bits(outZero[i]));
            }
        }

        Assert.True(ran > 0 || !Vector128.IsHardwareAccelerated);
    }

    /// <summary>
    /// In-cache throughput (#1939), single thread, best of 5: the conv micro-kernels' tiles (one segment of K values, L1-resident operands, no
    /// accumulate, bias) with the IEEE clip vs the chosen native one for Relu6 [0, 6] and Clip [-1, 1], and vs no clip for unbounded K chunks; the
    /// unary Clip / HardSigmoid / HardSwish loops over 4096 values (16 KB) IEEE vs native.
    /// </summary>
    [Fact]
    public void InCacheBench()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        var rng = new Random(7);
        var ptrs = stackalloc float*[16];
        foreach (var kernel in Kernels())
        {
            foreach (int k in new[] { 3, 16, 27, 64, 147, 576 })
            {
                var a = new float[kernel.Mr * k];
                var b = new float[k * kernel.Nb];
                var bias = new float[kernel.Nb];
                var c = new float[kernel.Mr * kernel.Nb];
                for (int i = 0; i < a.Length; i++)
                {
                    a[i] = rng.NextSingle() - 0.5f;
                }

                for (int i = 0; i < b.Length; i++)
                {
                    b[i] = rng.NextSingle() - 0.5f;
                }

                long reps = Math.Max(1000, 100_000_000L / ((long)(k + 1) * kernel.Mr * kernel.Nb));
                fixed (float* pa = a, pb = b, pbias = bias, pc = c)
                {
                    for (int i = 0; i < kernel.Mr; i++)
                    {
                        ptrs[i] = pa + i * k;
                    }

                    // Interleaved rounds (every variant once per round), best of 21: the machine is shared.
                    var best = new double[6];
                    Array.Fill(best, double.MaxValue);
                    for (int round = 0; round < 21; round++)
                    {
                        for (int variant = 0; variant < 6; variant++)
                        {
                            float lo = variant < 2 ? 0f : variant < 4 ? -1f : float.NegativeInfinity;
                            float hi = variant < 2 ? 6f : variant < 4 ? 1f : float.PositiveInfinity;
                            var fn = variant switch
                            {
                                1 => kernel.NativeZero,
                                3 => kernel.Native,
                                5 => kernel.None,
                                _ => kernel.Ieee,
                            };
                            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                            for (long r = 0; r < reps; r++)
                            {
                                fn(ptrs, 0, 1, 0, k, k, pb, pbias, false, pc, kernel.Nb, null, lo, hi);
                            }

                            best[variant] = Math.Min(best[variant], System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                        }
                    }

                    for (int variant = 0; variant < 6; variant++)
                    {
                        Console.Error.WriteLine($"{kernel.Name} K={k,3} {s_benchNames[variant]}: {best[variant] * 1e9 / reps:F2} ns / tile");
                    }
                }
            }
        }

        const int N = 4096;
        const int Reps = 50000;
        var x = new float[N];
        var y = new float[N];
        for (int i = 0; i < N; i++)
        {
            x[i] = (rng.NextSingle() - 0.5f) * 16f;
        }

        fixed (float* px = x, py = y)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                foreach (bool native in new[] { false, true })
                {
                    var kind = VectorClip.Choose(0f, 6f, native);
                    var zeroOne = VectorClip.Choose(0f, 1f, native);
                    for (int op = 0; op < 3; op++)
                    {
                        string name = op == 0 ? "Clip [0, 6] " : op == 1 ? "HardSigmoid " : "HardSwish   ";
                        double best = double.MaxValue;
                        for (int round = 0; round < 5; round++)
                        {
                            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                            for (int r = 0; r < Reps; r++)
                            {
                                _ = op == 0 ? ClipLoops.Clip(px, py, N, 0f, 6f, kind) : op == 1 ? ClipLoops.HardSigmoid(px, py, N, 0.2f, 0.5f, zeroOne) : ClipLoops.HardSwish(px, py, N, zeroOne);
                            }

                            best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                        }

                        if (pass == 1)
                        {
                            Console.Error.WriteLine($"{name} {(native ? "native" : "IEEE  ")} ({CpuIsa.Level}): {best * 1e9 / ((double)N * Reps):F4} ns / value");
                        }
                    }
                }
            }
        }
    }

    private static string? Mismatch(ClipKind kind, float[] k, float lo, float hi) => kind switch
    {
        ClipKind.Unbounded => MismatchOf<NoClip>(k, lo, hi),
        ClipKind.Native => MismatchOf<NativeClip>(k, lo, hi),
        ClipKind.NativeZero => MismatchOf<NativeZeroClip>(k, lo, hi),
        _ => MismatchOf<IeeeClip>(k, lo, hi),
    };

    /// <summary>The first value where <typeparamref name="TClip"/> differs from the scalar clip at any of the three widths, or null.</summary>
    private static string? MismatchOf<TClip>(float[] k, float lo, float hi)
        where TClip : struct, IVectorClip
    {
        for (int i = 0; i + 16 <= k.Length; i += 16)
        {
            var v = Vector512.Create(k.AsSpan(i, 16));
            var r512 = TClip.Clip(v, Vector512.Create(lo), Vector512.Create(hi));
            var r256 = Vector512.Create(TClip.Clip(v.GetLower(), Vector256.Create(lo), Vector256.Create(hi)), TClip.Clip(v.GetUpper(), Vector256.Create(lo), Vector256.Create(hi)));
            for (int j = 0; j < 16; j++)
            {
                float e = Math.Min(Math.Max(k[i + j], lo), hi);
                var r128 = TClip.Clip(Vector128.Create(k[i + j]), Vector128.Create(lo), Vector128.Create(hi)).GetElement(0);
                foreach (var (width, got) in new[] { (512, r512.GetElement(j)), (256, r256.GetElement(j)), (128, r128) })
                {
                    if (Bits(got) != Bits(e))
                    {
                        return $"{typeof(TClip).Name} {width}: k={k[i + j]:R} (0x{Bits(k[i + j]):X8}) [{lo}, {hi}] gives 0x{Bits(got):X8}, scalar 0x{Bits(e):X8}";
                    }
                }
            }
        }

        return null;
    }

    private static List<KernelCase> Kernels()
    {
        var all = new List<KernelCase>();
        if (Vector512.IsHardwareAccelerated && Avx512F.IsSupported)
        {
            all.Add(new KernelCase("Kernel8x32", 8, 32, &ChannelsLastConvOp.Kernel8x32<IeeeClip>, &ChannelsLastConvOp.Kernel8x32<NativeClip>,
                &ChannelsLastConvOp.Kernel8x32<NativeZeroClip>, &ChannelsLastConvOp.Kernel8x32<NoClip>, &ChannelsLastConvOp.Kernel8x32<SwappedClip>));
            all.Add(new KernelCase("Kernel12x16", 12, 16, &ChannelsLastConvOp.Kernel12x16<IeeeClip>, &ChannelsLastConvOp.Kernel12x16<NativeClip>,
                &ChannelsLastConvOp.Kernel12x16<NativeZeroClip>, &ChannelsLastConvOp.Kernel12x16<NoClip>, &ChannelsLastConvOp.Kernel12x16<SwappedClip>));
        }

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            all.Add(new KernelCase("Kernel6x16", 6, 16, &ChannelsLastConvOp.Kernel6x16<IeeeClip>, &ChannelsLastConvOp.Kernel6x16<NativeClip>,
                &ChannelsLastConvOp.Kernel6x16<NativeZeroClip>, &ChannelsLastConvOp.Kernel6x16<NoClip>, &ChannelsLastConvOp.Kernel6x16<SwappedClip>));
        }

        if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
        {
            all.Add(new KernelCase("Kernel6x16Neon", 6, 16, &ChannelsLastConvOp.Kernel6x16Neon<IeeeClip>, &ChannelsLastConvOp.Kernel6x16Neon<NativeClip>,
                &ChannelsLastConvOp.Kernel6x16Neon<NativeZeroClip>, &ChannelsLastConvOp.Kernel6x16Neon<NoClip>, &ChannelsLastConvOp.Kernel6x16Neon<SwappedClip>));
        }

        if (Vector128.IsHardwareAccelerated)
        {
            all.Add(new KernelCase("Kernel6x8V128", 6, 8, &ChannelsLastConvOp.Kernel6x8V128<IeeeClip>, &ChannelsLastConvOp.Kernel6x8V128<NativeClip>,
                &ChannelsLastConvOp.Kernel6x8V128<NativeZeroClip>, &ChannelsLastConvOp.Kernel6x8V128<NoClip>, &ChannelsLastConvOp.Kernel6x8V128<SwappedClip>));
        }

        return all;
    }

    /// <summary>One MR x NB tile with acc: the accumulators preloaded with special values (two rows of padding columns beyond NB check ldc).</summary>
    private static (float[] Input, float[] Output) RunKernel(KernelCase kernel, ClipKind? kind, float lo, float hi)
    {
        var special = SpecialValues();
        int ldc = kernel.Nb + 3;
        var c = new float[kernel.Mr * ldc];
        for (int i = 0; i < c.Length; i++)
        {
            // Tile values: every special value lands in some row's first NB columns (the padding gets values too).
            int r = i / ldc;
            int j = i - r * ldc;
            c[i] = j < kernel.Nb ? special[(r * kernel.Nb + j) % special.Length] : special[(i * 7) % special.Length];
        }

        var input = (float[])c.Clone();
        var zero = new float[4];
        var b = Enumerable.Repeat(-1f, kernel.Nb * 2).ToArray();
        fixed (float* pc = c, pz = zero, pb = b)
        {
            var ptrs = stackalloc float*[kernel.Mr];
            for (int i = 0; i < kernel.Mr; i++)
            {
                ptrs[i] = pz;
            }

            var fn = kind switch
            {
                null => kernel.Swapped,
                ClipKind.Native => kernel.Native,
                ClipKind.NativeZero => kernel.NativeZero,
                ClipKind.Unbounded => kernel.None,
                _ => kernel.Ieee,
            };
            fn(ptrs, 0, 1, 0, 1, 1, pb, null, true, pc, ldc, null, lo, hi);
        }

        // Compare only the tile's columns; the padding must be untouched.
        var tileIn = new List<float>();
        var tileOut = new List<float>();
        for (int r = 0; r < kernel.Mr; r++)
        {
            for (int j = 0; j < ldc; j++)
            {
                if (j < kernel.Nb)
                {
                    tileIn.Add(input[r * ldc + j]);
                    tileOut.Add(c[r * ldc + j]);
                }
                else
                {
                    Assert.Equal(Bits(input[r * ldc + j]), Bits(c[r * ldc + j]));
                }
            }
        }

        return ([.. tileIn], [.. tileOut]);
    }

    private static long ClipLoopsMutant(float* x, float* y, long n, float lo, float hi)
    {
        long i = 0;
        for (; i + 4 <= n; i += 4)
        {
            SwappedClip.Clip(Vector128.Load(x + i), Vector128.Create(lo), Vector128.Create(hi)).Store(y + i);
        }

        return i;
    }

    /// <summary>Special values (a multiple of 16): ±0, NaNs with payloads and both signs, ±∞, subnormals, values at and around common bounds.</summary>
    private static float[] SpecialValues()
    {
        var v = new List<float>
        {
            0f, -0f, float.NaN, -float.NaN, BitConverter.Int32BitsToSingle(unchecked((int)0xFFC01234)), BitConverter.Int32BitsToSingle(0x7FC05678),
            BitConverter.Int32BitsToSingle(0x7FFFFFFF), float.PositiveInfinity, float.NegativeInfinity, float.Epsilon, -float.Epsilon, 1e-40f, -1e-40f,
            1f, -1f, 6f, -6f, 6.0000005f, 5.9999995f, 127f, -128f, 127.5f, -128.5f, 255f, 256f, 0.5f, -0.5f, 3.4e38f, -3.4e38f, 2.2f, -3.7f, 1e-38f,
        };
        var rng = new Random(1939);
        while (v.Count % 16 != 0 || v.Count < 96)
        {
            v.Add((rng.NextSingle() - 0.5f) * 20f);
        }

        return [.. v];
    }

    private static void AssertSame(float expected, float actual, string what)
    {
        if (Bits(expected) != Bits(actual))
        {
            Assert.Fail($"{what}: 0x{Bits(actual):X8} ({actual:R}) vs expected 0x{Bits(expected):X8} ({expected:R})");
        }
    }

    private static int Bits(float v) => BitConverter.SingleToInt32Bits(v);

    /// <summary>The conv micro-kernel instantiations of one tile shape.</summary>
    private sealed class KernelCase(
        string name, int mr, int nb,
        delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> ieee,
        delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> native,
        delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> nativeZero,
        delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> none,
        delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> swapped)
    {
        public string Name => name;

        public int Mr => mr;

        public int Nb => nb;

        public delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> Ieee => ieee;

        public delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> Native => native;

        public delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> NativeZero => nativeZero;

        public delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> None => none;

        public delegate*<float**, int, int, int, int, int, float*, float*, bool, float*, long, float*, float, float, void> Swapped => swapped;
    }

    /// <summary>Mutant: the operands of the native clip swapped (<c>vminps(vmaxps(k, lo), hi)</c>) — a NaN k then gives the bound.</summary>
    private readonly struct SwappedClip : IVectorClip
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Clip(Vector512<float> k, Vector512<float> lo, Vector512<float> hi)
            => Avx512F.IsSupported ? Avx512F.Min(Avx512F.Max(k, lo), hi) : Vector512.Min(Vector512.Max(k, lo), hi);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Clip(Vector256<float> k, Vector256<float> lo, Vector256<float> hi)
            => Avx.IsSupported ? Avx.Min(Avx.Max(k, lo), hi) : Vector256.Min(Vector256.Max(k, lo), hi);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Clip(Vector128<float> k, Vector128<float> lo, Vector128<float> hi)
            => Sse.IsSupported ? Sse.Min(Sse.Max(k, lo), hi) : Vector128.Min(Vector128.Max(k, lo), hi);
    }
}
