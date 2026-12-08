using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The Arm64 fused integer dots (<see cref="IntDot.FusedDotSdot{TOps}"/>, #302; Q4_1 / Q5_1 / Q5_K / IQ4_NL / IQ4_XS #328; Q4_1_G64 #2353) on every sdot form the host can run (<c>sdot</c> and the
/// <c>neon</c> widening form on Arm64, the SSSE3 emulation and the SSE2 pair-dot form of the generic 128-bit tier on x86, #2124) against the scalar dot of the decoded rows: the integer sums are exact,
/// only the float order differs; every form gives the same bits, and the two-row dots each row's one-row result.
/// </summary>
public unsafe class IntDotSdotTests
{
    private static readonly string[] s_types = ["q8_0", "q4_0", "q5_0", "q4_k", "q6_k", "q4_1", "q5_1", "q5_k", "iq4_nl", "iq4_xs", "q4_1_g64"];

    /// <summary>The sdot forms this host runs.</summary>
    public static IEnumerable<object[]> Forms()
    {
        if (Dp.IsSupported && AdvSimd.Arm64.IsSupported)
        {
            yield return ["neondot"];
        }

        if (AdvSimd.Arm64.IsSupported)
        {
            yield return ["neon"];
        }

        if (Ssse3.IsSupported)
        {
            yield return ["ssse3"];
        }

        if (IntDotSdotV128.IsSupported)
        {
            yield return ["v128"];
        }
    }

    /// <summary>Weight types and row lengths (odd block counts for the 32-value formats, one to eight blocks for the K-quants).</summary>
    public static IEnumerable<object[]> Shapes()
    {
        foreach (var form in Forms())
        {
            foreach (var (type, k) in new[]
            {
                ("q8_0", 32), ("q8_0", 96), ("q8_0", 4096), ("q4_0", 32), ("q4_0", 160), ("q4_0", 2048), ("q5_0", 32), ("q5_0", 224),
                ("q5_0", 896), ("q4_k", 256), ("q4_k", 512), ("q4_k", 2048), ("q6_k", 256), ("q6_k", 768), ("q6_k", 2048),
                ("q4_1", 32), ("q4_1", 160), ("q4_1", 2048), ("q5_1", 32), ("q5_1", 224), ("q5_1", 896), ("iq4_nl", 32), ("iq4_nl", 96),
                ("iq4_nl", 2048), ("q5_k", 256), ("q5_k", 768), ("q5_k", 2048), ("iq4_xs", 256), ("iq4_xs", 512), ("iq4_xs", 2048),
                ("q4_1_g64", 64), ("q4_1_g64", 320), ("q4_1_g64", 2048),
            })
            {
                yield return [form[0], type, k];
            }
        }
    }

    [Theory, MemberData(nameof(Shapes))]
    public void RandomRowsMatchDecodedDot(string form, string type, int k)
    {
        var dt = DataType.Get(type);
        var format = Quant.FormatOf(dt)!.Value;
        const int Rows = 6;
        var weights = RandomRows(dt, format, k, Rows, seed: k + type.Length);
        var x = Kit.Rand(k, 11, 2f);
        using var row = new ActivationRow(k);
        fixed (float* px = x)
        {
            IntDot.Quantize(px, k, row.Q8);
        }

        long rowBytes = dt.ByteSize(k);
        fixed (byte* w = weights)
        {
            for (int r = 0; r < Rows; r++)
            {
                AssertMatches(form, format, w + r * rowBytes, row.Q8, k, $"{type} k={k} row {r}");
            }
        }
    }

    /// <summary>The ggml-quantized fixture records of the sdot formats.</summary>
    [Fact]
    public void FixtureRowsMatchDecodedDot()
    {
        var records = GgmlDequantTests.Load();
        int checkedRows = 0;
        // Every other record (as IntDotTests.DecoderRecords): the odd ones are random bytes, whose f16 scales may be NaN or infinite.
        for (int i = 0; i < records.Count; i += 2)
        {
            var record = records[i];
            if (!s_types.Contains(record.Type.Name))
            {
                continue;
            }

            var format = Quant.FormatOf(record.Type)!.Value;
            int k = record.Cols;
            long rowBytes = record.Type.ByteSize(k);
            var x = Kit.Rand(k, 9, 3f);
            using var row = new ActivationRow(k);
            fixed (float* px = x)
            fixed (byte* src = record.Blocks)
            {
                IntDot.Quantize(px, k, row.Q8);
                for (int r = 0; r < record.Rows; r++)
                {
                    foreach (var form in Forms())
                    {
                        AssertMatches((string)form[0], format, src + r * rowBytes, row.Q8, k, $"{record.Type.Name} record row {r}");
                    }

                    checkedRows++;
                }
            }
        }

        Assert.True(checkedRows > 0 || !Forms().Any());
    }

    /// <summary>The two-row dots give each row's one-row result bit for bit (odd block counts for the 32-value formats).</summary>
    [Theory]
    [InlineData("q8_0", 32), InlineData("q8_0", 96), InlineData("q8_0", 1024), InlineData("q4_0", 32), InlineData("q4_0", 160), InlineData("q4_0", 2048),
     InlineData("q5_0", 32), InlineData("q5_0", 224), InlineData("q5_0", 896), InlineData("q4_k", 512), InlineData("q4_k", 2048), InlineData("q6_k", 512),
     InlineData("q6_k", 1024), InlineData("q4_1", 32), InlineData("q4_1", 160), InlineData("q5_1", 224), InlineData("q5_1", 896),
     InlineData("iq4_nl", 96), InlineData("iq4_nl", 1024), InlineData("q5_k", 512), InlineData("q5_k", 1024), InlineData("iq4_xs", 256),
     InlineData("iq4_xs", 1024), InlineData("q4_1_g64", 64), InlineData("q4_1_g64", 320), InlineData("q4_1_g64", 2048)]
    public void TwoRowsMatchOneRow(string type, int k)
    {
        var dt = DataType.Get(type);
        var format = Quant.FormatOf(dt)!.Value;
        const int Rows = 6;
        var weights = RandomRows(dt, format, k, Rows, seed: 4);
        var x = Kit.Rand(k, 5, 2f);
        long rowBytes = dt.ByteSize(k);
        using var row = new ActivationRow(k);
        fixed (float* px = x)
        fixed (byte* w = weights)
        {
            IntDot.Quantize(px, k, row.Q8);
            foreach (var form in Forms())
            {
                for (int r = 0; r + 1 < Rows; r += 2)
                {
                    TwoRows((string)form[0], format, w + r * rowBytes, w + (r + 1) * rowBytes, row.Q8, k, out float first, out float second);
                    Assert.Equal(OneRow((string)form[0], format, w + r * rowBytes, row.Q8, k), first);
                    Assert.Equal(OneRow((string)form[0], format, w + (r + 1) * rowBytes, row.Q8, k), second);
                }
            }
        }
    }

    /// <summary>
    /// Q4_1_G64 (#2353) gives Q4_1's bits on the same values stored as Q4_1 (each 64-value block split into two 32-value blocks with
    /// the shared scale and offset), one row and two rows, on every form.
    /// </summary>
    [Theory]
    [InlineData(64), InlineData(320), InlineData(2048)]
    public void Q4_1G64MatchesQ4_1(int k)
    {
        const int Rows = 4;
        var dt = DataType.Q4_1_G64;
        var g64 = RandomRows(dt, WeightFormat.Q4_1_G64, k, Rows, seed: 2353 + k);
        var q4_1 = new byte[g64.Length / 36 * 40];
        for (int b = 0; b < g64.Length / 36; b++)
        {
            for (int run = 0; run < 2; run++)
            {
                var half = q4_1.AsSpan((2 * b + run) * 20, 20);
                g64.AsSpan(b * 36, 4).CopyTo(half);
                g64.AsSpan(b * 36 + 4 + 16 * run, 16).CopyTo(half[4..]);
            }
        }

        var x = Kit.Rand(k, 17, 2f);
        long rowBytes = dt.ByteSize(k);
        long q4_1RowBytes = DataType.Q4_1.ByteSize(k);
        using var row = new ActivationRow(k);
        fixed (float* px = x)
        fixed (byte* w = g64, w1 = q4_1)
        {
            IntDot.Quantize(px, k, row.Q8);
            foreach (var form in Forms())
            {
                string f = (string)form[0];
                for (int r = 0; r + 1 < Rows; r += 2)
                {
                    float first = OneRow(f, WeightFormat.Q4_1, w1 + r * q4_1RowBytes, row.Q8, k);
                    float second = OneRow(f, WeightFormat.Q4_1, w1 + (r + 1) * q4_1RowBytes, row.Q8, k);
                    Assert.Equal(first, OneRow(f, WeightFormat.Q4_1_G64, w + r * rowBytes, row.Q8, k));
                    Assert.Equal(second, OneRow(f, WeightFormat.Q4_1_G64, w + (r + 1) * rowBytes, row.Q8, k));
                    TwoRows(f, WeightFormat.Q4_1_G64, w + r * rowBytes, w + (r + 1) * rowBytes, row.Q8, k, out float pairFirst, out float pairSecond);
                    Assert.Equal(first, pairFirst);
                    Assert.Equal(second, pairSecond);
                }
            }
        }
    }

    /// <summary>Both fifth-bit spreads (<see cref="Q5SpreadTable"/>, <see cref="Q5SpreadCompare"/>) give the same bits on every form, for Q5_0 and Q5_1 (#345), as the default one- and two-row dots (#348).</summary>
    [Theory]
    [InlineData("q5_0", 32), InlineData("q5_0", 224), InlineData("q5_0", 896), InlineData("q5_1", 32), InlineData("q5_1", 224), InlineData("q5_1", 896)]
    public void Q5SpreadsMatch(string type, int k)
    {
        var dt = DataType.Get(type);
        var format = Quant.FormatOf(dt)!.Value;
        const int Rows = 8;
        var weights = RandomRows(dt, format, k, Rows, seed: 26 + k + (type == "q5_1" ? 1 : 0));
        var x = Kit.Rand(k, 13, 2f);
        long rowBytes = dt.ByteSize(k);
        using var row = new ActivationRow(k);
        fixed (float* px = x)
        fixed (byte* w = weights)
        {
            IntDot.Quantize(px, k, row.Q8);
            foreach (var form in Forms())
            {
                for (int r = 0; r < Rows; r++)
                {
                    byte* p = w + r * rowBytes;
                    Assert.Equal(Q5Row((string)form[0], format, false, p, row.Q8, k), Q5Row((string)form[0], format, true, p, row.Q8, k));
                    Assert.Equal(OneRow((string)form[0], format, p, row.Q8, k), Q5Row((string)form[0], format, true, p, row.Q8, k));
                    byte* next = w + (r + 1) % Rows * rowBytes;
                    TwoRows((string)form[0], format, p, next, row.Q8, k, out float first, out float second);
                    Assert.Equal(Q5Row((string)form[0], format, true, p, row.Q8, k), first);
                    Assert.Equal(Q5Row((string)form[0], format, true, next, row.Q8, k), second);
                }
            }
        }
    }

    /// <summary>
    /// <see cref="IntDotSdotV128"/>'s lanes are <c>sdot</c>'s (sums of four byte products) on random and extreme bytes (-128 weights,
    /// ±127 activations), and its portable pair dot gives the intrinsic's int32 lanes while a product fits int16 (#2124).
    /// </summary>
    [Fact]
    public void V128LanesAreSdotLanes()
    {
        var rng = new Random(2124);
        var w = new sbyte[16];
        var q = new sbyte[16];
        for (int n = 0; n < 2000; n++)
        {
            for (int i = 0; i < 16; i++)
            {
                w[i] = n % 4 == 0 ? (sbyte)-128 : (sbyte)rng.Next(-128, 128);
                q[i] = n % 4 == 1 ? (sbyte)(rng.Next(2) == 0 ? -127 : 127) : (sbyte)rng.Next(-127, 128);
            }

            var acc = Vector128.Create(n, -n, 7, int.MaxValue / 2);
            var lanes = IntDotSdotV128.Dot(acc, Vector128.Create(w), Vector128.Create(q));
            for (int j = 0; j < 4; j++)
            {
                int expected = acc[j];
                for (int i = 4 * j; i < 4 * j + 4; i++)
                {
                    expected += w[i] * q[i];
                }

                Assert.Equal(expected, lanes[j]);
            }

            var a = Vector128.Create((short)(byte)w[0], (byte)w[1], (byte)w[2], (byte)w[3], (byte)w[4], (byte)w[5], (byte)w[6], (byte)w[7]);
            var b = Vector128.Create((short)q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
            Assert.Equal(IntDotSdotV128.PairDot(a, b), IntDotSdotV128.PairDotPortable(a, b));
        }
    }

    /// <summary>The spread table itself: byte i of each qh byte's entry is 16 where bit i is clear.</summary>
    [Fact]
    public void Q5SpreadTableBytes()
    {
        var qh = new byte[4];
        var rng = new Random(5);
        for (int n = 0; n < 256; n++)
        {
            qh[0] = (byte)n;
            qh[1] = (byte)(255 - n);
            qh[2] = (byte)rng.Next(256);
            qh[3] = (byte)rng.Next(256);
            uint bits = BitConverter.ToUInt32(qh);
            fixed (byte* p = qh)
            {
                Q5SpreadTable.Spread(p, out var low, out var high);
                Q5SpreadCompare.Spread(p, out var low2, out var high2);
                Assert.Equal(low, low2);
                Assert.Equal(high, high2);
                for (int j = 0; j < 16; j++)
                {
                    Assert.Equal((bits >> j & 1) == 0 ? 16 : 0, low[j]);
                    Assert.Equal((bits >> (16 + j) & 1) == 0 ? 16 : 0, high[j]);
                }
            }
        }
    }

    /// <summary>The host's dispatch (<see cref="IntDot.FusedDot"/>) takes the sdot kernels where it uses them.</summary>
    [Fact]
    public void HostDispatchUsesSdotKernels()
    {
        if (!IntDot.UsesSdotFusedDot)
        {
            return;
        }

        foreach (var type in s_types)
        {
            var dt = DataType.Get(type);
            var format = Quant.FormatOf(dt)!.Value;
            Assert.True(IntDot.HasFusedDot(format), type);
            const int K = 512;
            var weights = RandomRows(dt, format, K, 1, seed: 2);
            var x = Kit.Rand(K, 3, 1f);
            using var row = new ActivationRow(K);
            fixed (float* px = x)
            fixed (byte* w = weights)
            {
                IntDot.Quantize(px, K, row.Q8);
                float expected = OneRow((string)Forms().First()[0], format, w, row.Q8, K);
                Assert.Equal(expected, IntDot.FusedDot(format, w, row.Q8, K));
            }
        }
    }

    /// <summary>
    /// Single-thread matvec throughput of the host's fused dot against Decode + Dot (<c>SHARPLIGHT_BENCH=1</c>; printed as
    /// <c>int dot ...</c> lines, which macos.yml turns into notices): weight GB/s over 16 MiB of rows (from memory, as in decode).
    /// </summary>
    [Fact]
    public void MatvecMicroBench()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int K = 1024;
        var x = Kit.Rand(K, 7, 1f);
        using var row = new ActivationRow(K);
        fixed (float* px = x)
        {
            IntDot.Quantize(px, K, row.Q8);
        }

        var u = (byte*)NativeMemory.AlignedAlloc((nuint)IntDot.DecodedBytes(K), 64);
        float* a = (float*)(u + K);
        float* b = a + K / IntDot.GroupSize;
        var level = CpuIsa.Level;
        foreach (var type in s_types)
        {
            var dt = DataType.Get(type);
            var format = Quant.FormatOf(dt)!.Value;
            if (!IntDot.HasFusedDot(format))
            {
                continue;
            }

            long rowBytes = dt.ByteSize(K);
            foreach (long totalBytes in new long[] { 16L << 20 })
            {
                int rows = (int)(totalBytes / rowBytes);
                var weights = RandomRows(dt, format, K, rows, seed: 1);
                float sink = 0f;
                fixed (byte* pinned = weights)
                {
                    byte* w = pinned;
                    double decoded = Best(() =>
                    {
                        for (int r = 0; r < rows; r++)
                        {
                            IntDot.Decode(format, w + r * rowBytes, K, u, a, b);
                            sink += IntDot.Dot(level, u, a, b, IntDot.HasSmallCodes(format), row.Q8, K);
                        }
                    });
                    Action fusedPass = () =>
                    {
                        for (int r = 0; r < rows; r++)
                        {
                            sink += IntDot.FusedDot(format, w + r * rowBytes, row.Q8, K);
                        }
                    };
                    Action pairPass = () =>
                    {
                        for (int r = 0; r + 1 < rows; r += 2)
                        {
                            IntDot.FusedDot2(format, w + r * rowBytes, w + (r + 1) * rowBytes, row.Q8, K, out float first, out float second);
                            sink += first + second;
                        }
                    };

                    // One-row and two-row passes alternate, so both see the same memory traffic of other processes.
                    // #354: on the host's sdot form, Q5_0 / Q5_1 (#345) fifth-bit spread passes (#326) join the same loop, so
                    // the spread line's figures and the fused figure (the form's default, #342) compare directly.
                    bool spreads = format is WeightFormat.Q5_0 or WeightFormat.Q5_1 && IntDot.UsesSdotFusedDot;
                    string isa = CpuIsa.Name(level);
                    string form = isa is "neondot" or "neon" ? isa : "ssse3";
                    var passes = new List<Action> { fusedPass };
                    int pairIndex = -1;
                    if (IntDot.HasFusedDot2(format))
                    {
                        pairIndex = passes.Count;
                        passes.Add(pairPass);
                    }

                    int spreadIndex = passes.Count;
                    if (spreads)
                    {
                        foreach (bool table in new[] { true, false })
                        {
                            passes.Add(() =>
                            {
                                for (int r = 0; r < rows; r++)
                                {
                                    sink += Q5Row(form, format, table, w + r * rowBytes, row.Q8, K);
                                }
                            });
                        }
                    }

                    double[] best = passes.Count > 1 ? Best(passes.ToArray()) : new[] { Best(fusedPass) };
                    double fused = best[0];
                    double pairs = pairIndex >= 0 ? best[pairIndex] : double.NaN;
                    double bytes = (double)rows * rowBytes;
                    double pairBytes = (double)(rows & ~1) * rowBytes;
                    if (spreads)
                    {
                        double table = best[spreadIndex];
                        double compare = best[spreadIndex + 1];
                        Console.Error.WriteLine($"int dot {type} {isa} spread ({form}) k={K}: table {bytes / table / 1e9:F1} GB/s, "
                            + $"cmtst {bytes / compare / 1e9:F1} GB/s ({compare / table:F2}x) single thread");
                    }

                    Console.Error.WriteLine($"int dot {type} {CpuIsa.Name(level)} k={K} {(totalBytes >> 10)} KiB: decode+dot {bytes / decoded / 1e9:F1} GB/s, "
                        + $"fused {bytes / fused / 1e9:F1} GB/s ({decoded / fused:F2}x), row pairs {pairBytes / pairs / 1e9:F1} GB/s "
                        + $"({pairBytes / pairs / (bytes / fused):F2}x of fused) single thread{(float.IsNaN(sink) ? " (nan)" : "")}");
                }
            }
        }

        NativeMemory.AlignedFree(u);
    }

    /// <summary>The best times of several passes run alternately (25 rounds), so all see the same memory traffic of other processes.</summary>
    private static double[] Best(params Action[] passes)
    {
        foreach (var pass in passes)
        {
            pass();
        }

        var best = new double[passes.Length];
        Array.Fill(best, double.MaxValue);
        for (int round = 0; round < 25; round++)
        {
            for (int i = 0; i < passes.Length; i++)
            {
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                passes[i]();
                best[i] = Math.Min(best[i], System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
        }

        return best;
    }

    private static double Best(Action pass)
    {
        pass();
        double best = double.MaxValue;
        for (int round = 0; round < 7; round++)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            pass();
            best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
        }

        return best;
    }

    private static void AssertMatches(string form, WeightFormat format, byte* w, Q8Row x, int k, string label)
    {
        var u = new byte[k];
        var a = new float[k / IntDot.GroupSize];
        var b = new float[k / IntDot.GroupSize];
        fixed (byte* pu = u)
        fixed (float* pa = a, pb = b)
        {
            IntDot.Decode(format, w, k, pu, pa, pb);
            float expected = IntDot.Dot(CpuIsaLevel.Scalar, pu, pa, pb, IntDot.HasSmallCodes(format), x, k);
            float actual = OneRow(form, format, w, x, k);
            double magnitude = 0;
            for (int i = 0; i < k; i++)
            {
                magnitude += Math.Abs((a[i / IntDot.GroupSize] * u[i] + b[i / IntDot.GroupSize]) * x.Q[i] * x.LaneScales[i / 4]);
            }

            Assert.True(Math.Abs(expected - actual) <= 1e-5 * magnitude + 1e-6, $"{form} {label}: {actual} vs {expected} (magnitude {magnitude})");
            foreach (var other in Forms())
            {
                Assert.Equal(actual, OneRow((string)other[0], format, w, x, k));
            }
        }
    }

    private static float OneRow(string form, WeightFormat f, byte* w, Q8Row x, int k) => form switch
    {
        "neondot" => IntDot.FusedDotSdot<IntDotSdotNeon>(f, w, x, k),
        "neon" => IntDot.FusedDotSdot<IntDotSdotWidenNeon>(f, w, x, k),
        "v128" => IntDot.FusedDotSdot<IntDotSdotV128>(f, w, x, k),
        _ => IntDot.FusedDotSdot<IntDotSdotSsse3>(f, w, x, k),
    };

    private static float Q5Row(string form, WeightFormat f, bool table, byte* w, Q8Row x, int k) => (f, form, table) switch
    {
        (WeightFormat.Q5_1, "neondot", true) => IntDot.DotQ5_1Sdot<IntDotSdotNeon, Q5SpreadTable>(w, x, k),
        (WeightFormat.Q5_1, "neondot", false) => IntDot.DotQ5_1Sdot<IntDotSdotNeon, Q5SpreadCompare>(w, x, k),
        (WeightFormat.Q5_1, "neon", true) => IntDot.DotQ5_1Sdot<IntDotSdotWidenNeon, Q5SpreadTable>(w, x, k),
        (WeightFormat.Q5_1, "neon", false) => IntDot.DotQ5_1Sdot<IntDotSdotWidenNeon, Q5SpreadCompare>(w, x, k),
        (WeightFormat.Q5_1, "v128", true) => IntDot.DotQ5_1Sdot<IntDotSdotV128, Q5SpreadTable>(w, x, k),
        (WeightFormat.Q5_1, "v128", false) => IntDot.DotQ5_1Sdot<IntDotSdotV128, Q5SpreadCompare>(w, x, k),
        (WeightFormat.Q5_1, _, true) => IntDot.DotQ5_1Sdot<IntDotSdotSsse3, Q5SpreadTable>(w, x, k),
        (WeightFormat.Q5_1, _, false) => IntDot.DotQ5_1Sdot<IntDotSdotSsse3, Q5SpreadCompare>(w, x, k),
        (_, "neondot", true) => IntDot.DotQ5_0Sdot<IntDotSdotNeon, Q5SpreadTable>(w, x, k),
        (_, "neondot", false) => IntDot.DotQ5_0Sdot<IntDotSdotNeon, Q5SpreadCompare>(w, x, k),
        (_, "neon", true) => IntDot.DotQ5_0Sdot<IntDotSdotWidenNeon, Q5SpreadTable>(w, x, k),
        (_, "neon", false) => IntDot.DotQ5_0Sdot<IntDotSdotWidenNeon, Q5SpreadCompare>(w, x, k),
        (_, "v128", true) => IntDot.DotQ5_0Sdot<IntDotSdotV128, Q5SpreadTable>(w, x, k),
        (_, "v128", false) => IntDot.DotQ5_0Sdot<IntDotSdotV128, Q5SpreadCompare>(w, x, k),
        (_, _, true) => IntDot.DotQ5_0Sdot<IntDotSdotSsse3, Q5SpreadTable>(w, x, k),
        _ => IntDot.DotQ5_0Sdot<IntDotSdotSsse3, Q5SpreadCompare>(w, x, k),
    };

    private static void TwoRows(string form, WeightFormat f, byte* w0, byte* w1, Q8Row x, int k, out float r0, out float r1)
    {
        switch (form)
        {
            case "neondot":
                IntDot.FusedDot2Sdot<IntDotSdotNeon>(f, w0, w1, x, k, out r0, out r1);
                break;
            case "neon":
                IntDot.FusedDot2Sdot<IntDotSdotWidenNeon>(f, w0, w1, x, k, out r0, out r1);
                break;
            case "v128":
                IntDot.FusedDot2Sdot<IntDotSdotV128>(f, w0, w1, x, k, out r0, out r1);
                break;
            default:
                IntDot.FusedDot2Sdot<IntDotSdotSsse3>(f, w0, w1, x, k, out r0, out r1);
                break;
        }
    }

    /// <summary>Random block bytes (every code, Q8_0's -128 included) with finite f16 scales.</summary>
    private static byte[] RandomRows(DataType dt, WeightFormat format, int k, int rows, int seed)
    {
        var weights = new byte[rows * dt.ByteSize(k)];
        new Random(seed).NextBytes(weights);
        int[] halves = format switch
        {
            WeightFormat.Q4_K or WeightFormat.Q5_K or WeightFormat.Q4_1 or WeightFormat.Q5_1 or WeightFormat.Q4_1_G64 => [0, 2],
            WeightFormat.Q6_K => [208],
            _ => [0],
        };
        for (long blk = 0; blk < weights.Length / dt.BlockBytes; blk++)
        {
            foreach (int at in halves)
            {
                float v = (0.01f + 0.001f * (blk % 9)) * (at == 2 ? 0.5f : 1f) * (blk % 5 == 3 ? -1f : 1f);
                BitConverter.TryWriteBytes(weights.AsSpan((int)(blk * dt.BlockBytes) + at, 2), (Half)v);
            }
        }

        return weights;
    }
}
