using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The integer GEMM of prompt-sized quantized matmuls (<see cref="IntGemm"/>, #80) against the scalar integer dot of every row
/// (<see cref="IntDot.Dot"/> on the same quantized activations and decoded weights): the int32 sums are exact, only the float
/// accumulation order differs. Weights are rows of ggml-quantized fixture blocks, wide enough for several K chunks and partial tiles.
/// Run the suite under <c>SHARPLIGHT_CPU_ISA=avx512|avxvnni|avx2|v128</c> too: the tile kind is fixed per process. The Arm64 <c>sdot</c>
/// tile runs on x86 with <c>SHARPLIGHT_CPU_ISA=v128 SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1</c> (SSSE3 emulation, same packing and kernel).
/// </summary>
public unsafe class IntGemmTests
{
    public static IEnumerable<object[]> Formats() => IntDotTests.DecoderRecords();

    /// <summary>The multipliers and offsets of the formats grouped by 32 are equal for both 16-value halves of every 32 values.</summary>
    [Theory, MemberData(nameof(Formats))]
    public void GroupOfMatchesDecoder(int index, string label)
    {
        var record = GgmlDequantTests.Load()[index];
        var format = Quant.FormatOf(record.Type)!.Value;
        if (IntGemm.GroupOf(format) == IntDot.GroupSize)
        {
            return;
        }

        int k = record.Cols;
        long rowBytes = record.Type.ByteSize(k);
        var u = new byte[k];
        var a = new float[k / IntDot.GroupSize];
        var b = new float[k / IntDot.GroupSize];
        for (int r = 0; r < record.Rows; r++)
        {
            fixed (byte* src = record.Blocks, pu = u)
            fixed (float* pa = a, pb = b)
            {
                IntDot.Decode(format, src + r * rowBytes, k, pu, pa, pb);
            }

            for (int g = 0; g < a.Length; g += 2)
            {
                Assert.True(a[g] == a[g + 1] && b[g] == b[g + 1], $"{label} row {r} group {g}: ({a[g]}, {b[g]}) vs ({a[g + 1]}, {b[g + 1]})");
            }
        }
    }

    [Theory, MemberData(nameof(Formats))]
    public void MatchesRowDots(int index, string label)
    {
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        var record = GgmlDequantTests.Load()[index];
        var format = Quant.FormatOf(record.Type)!.Value;
        const int N = 70;
        int reps = (int)Math.Ceiling(1100.0 / record.Cols);
        int k = record.Cols * reps;
        long srcRowBytes = record.Type.ByteSize(record.Cols);
        long rowBytes = record.Type.ByteSize(k);
        var weights = new byte[N * rowBytes];
        for (int n = 0; n < N; n++)
        {
            for (int j = 0; j < reps; j++)
            {
                int src = (n + j) % record.Rows;
                Array.Copy(record.Blocks, src * srcRowBytes, weights, n * rowBytes + j * srcRowBytes, srcRowBytes);
            }
        }

        // Below MatMulOp.IntGemmAccelerateMinRows: from there Macs with SME compute a share of the columns on Accelerate (#1795,
        // HybridIntGemmTests), not on the integer tiles compared here.
        foreach (int m in new[] { MatMulOp.IntGemmMinRows, 37, Math.Min(70, MatMulOp.IntGemmAccelerateMinRows - 1) })
        {
            var tg = new TestGraph();
            var w = tg.W("w", record.Type, new Shape(N, k), weights, zeroCopy: false);
            var xin = tg.InF("x", TestGraph.T, k);
            tg.B.Output("y", tg.B.MatMul(xin, w));
            using var model = Kit.Compile(tg.B.Build(), maxTokens: 128, intDot: true);
            var x = Kit.Rand(m * k, 31 + m, 2f);
            Kit.Set(model, xin, x);
            var p = Kit.P(m);
            model.Run(p);
            var y = Kit.Out(model, "y", p);
            Compare(format, weights, rowBytes, N, k, x, m, y, $"{label} M={m}");
        }
    }

    /// <summary>
    /// The MLX group-64 forms with a free offset per block (#2409): q8_1_g64 / q8_1b_g64 (codes up to 255, so the signed tiers center
    /// them by 128 and must keep the offsets, unlike Q8_0's) and q6_1_g64, through the single-row integer dot (M = 1) and the integer
    /// GEMM, against the scalar row dots. Random codes under realistic scales and offsets (mlx-lm: offset = min of the group).
    /// </summary>
    [Theory]
    [InlineData("q8_1_g64")]
    [InlineData("q8_1b_g64")]
    [InlineData("q6_1_g64")]
    public void MlxGroupFormatsMatchRowDots(string type)
    {
        var dt = DataType.Get(type);
        var format = Quant.FormatOf(dt)!.Value;
        const int N = 70;
        const int K = 1152;
        long rowBytes = dt.ByteSize(K);
        var weights = new byte[N * rowBytes];
        var rng = new Random(2409);
        rng.NextBytes(weights);
        for (long o = 0; o < weights.Length; o += dt.BlockBytes)
        {
            float d = (float)(rng.NextDouble() * 0.002 + 1e-4);
            float m = -d * rng.Next(dt == DataType.Q6_1_G64 ? 64 : 256) * 0.5f;
            var head = weights.AsSpan((int)o, 4);
            if (dt == DataType.Q8_1B_G64)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(head, BFloat16.FromFloat(d));
                BinaryPrimitives.WriteUInt16LittleEndian(head[2..], BFloat16.FromFloat(m));
            }
            else
            {
                BinaryPrimitives.WriteHalfLittleEndian(head, (Half)d);
                BinaryPrimitives.WriteHalfLittleEndian(head[2..], (Half)m);
            }
        }

        var ms = IntGemm.Enabled ? new[] { 1, MatMulOp.IntGemmMinRows, 37 } : new[] { 1 };
        foreach (int m in ms)
        {
            var tg = new TestGraph();
            var w = tg.W("w", dt, new Shape(N, K), weights, zeroCopy: false);
            var xin = tg.InF("x", TestGraph.T, K);
            tg.B.Output("y", tg.B.MatMul(xin, w));
            using var model = Kit.Compile(tg.B.Build(), maxTokens: 128, intDot: true);
            var x = Kit.Rand(m * K, 47 + m, 2f);
            Kit.Set(model, xin, x);
            var p = Kit.P(m);
            model.Run(p);
            var y = Kit.Out(model, "y", p);
            Compare(format, weights, rowBytes, N, K, x, m, y, $"{type} M={m}");
        }
    }

    /// <summary>
    /// The vectorized panel packing (<see cref="IntGemm.PackB"/>, #290) writes exactly the bytes of the scalar per-row interleave it
    /// replaced, for full and partial panels, both chunk positions and plain and signed chunks.
    /// </summary>
    [Theory, MemberData(nameof(Formats))]
    public void PackBMatchesScalarInterleave(int index, string label)
    {
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        var record = GgmlDequantTests.Load()[index];
        var format = Quant.FormatOf(record.Type)!.Value;
        int nr = IntGemm.NR;
        int reps = (int)Math.Ceiling(1100.0 / record.Cols);
        int k = record.Cols * reps;
        long srcRowBytes = record.Type.ByteSize(record.Cols);
        long rowBytes = record.Type.ByteSize(k);
        var weights = new byte[nr * rowBytes];
        for (int n = 0; n < nr; n++)
        {
            for (int j = 0; j < reps; j++)
            {
                Array.Copy(record.Blocks, (n + j) % record.Rows * srcRowBytes, weights, n * rowBytes + j * srcRowBytes, srcRowBytes);
            }
        }

        int group = IntGemm.GroupOf(format);
        long scratchBytes = IntGemm.PackBScratchBytes(IntGemm.KC);
        byte* scratch = (byte*)NativeMemory.AlignedAlloc((nuint)scratchBytes, 64);
        try
        {
            // Signed chunks only exist on tiers that shift the codes (NeedsSigns: x86 without VNNI, sdot); VNNI tiles multiply the
            // unsigned codes, so production never packs a signed chunk there and the reference's sign-byte layout would not fit (#316).
            foreach (bool signs in IntGemm.NeedsSigns(smallCodes: false) ? new[] { false, true } : new[] { false })
            {
                long chunkBytes = IntGemm.BChunkBytes(IntGemm.KC, group, signs);
                var expected = new byte[chunkBytes];
                var actual = new byte[chunkBytes];
                foreach (int cols in new[] { nr, nr - 1, 3, 1 })
                {
                    for (long kb = 0; kb < k; kb += IntGemm.KC)
                    {
                        int kc = (int)Math.Min(IntGemm.KC, k - kb);
                        Array.Fill(expected, (byte)0xA5);
                        Array.Fill(actual, (byte)0xA5);
                        new Span<byte>(scratch, (int)scratchBytes).Fill(0x5A);
                        fixed (byte* w = weights, pe = expected, pa = actual)
                        {
                            ReferencePackB(format, w, rowBytes, cols, kb, kc, group, signs, pe);
                            IntGemm.PackB(format, w, rowBytes, cols, kb, kc, group, signs, pa, scratch);
                        }

                        long used = IntGemm.BChunkBytes(kc, group, signs);
                        int diff = Enumerable.Range(0, (int)used).FirstOrDefault(i => expected[i] != actual[i], -1);
                        Assert.True(diff < 0, $"{label} signs={signs} cols={cols} kb={kb}: byte {diff} of {used}");
                    }
                }
            }
        }
        finally
        {
            NativeMemory.AlignedFree(scratch);
        }
    }

    /// <summary>
    /// The scalar PackB of #80 / #293: decode a row, then a strided interleave (and a sign split or u - 128 flip) per row; on sdot
    /// symmetric small-code formats store u - their zero point (#343) and Q6_K its integer sub-block scales.
    /// </summary>
    private static void ReferencePackB(WeightFormat fmt, byte* w, long rowBytes, int cols, long kb, int kc, int group, bool signs, byte* dst)
    {
        int nr = IntGemm.NR;
        int steps = kc / 4;
        int groups = kc / group;
        int* q = (int*)dst;
        var layout = IntGemm.LayoutOf(fmt, group, signs);
        bool subScales = layout == IntGemmChunkLayout.SubScales;
        int center = !IntGemm.UsesSdot ? 0 : signs ? 128 : fmt switch
        {
            WeightFormat.Q4_0 => 8,
            WeightFormat.Q5_0 or WeightFormat.MXFP4 => 16,
            WeightFormat.Q6_K => 32,
            WeightFormat.IQ2_XXS or WeightFormat.IQ2_XS or WeightFormat.IQ2_S or WeightFormat.IQ3_XXS or WeightFormat.IQ3_S => 64,
            _ => 0,
        };
        bool flip = center != 0;
        signs &= !IntGemm.UsesSdot;
        int* sg = signs ? q + (long)steps * nr : null;
        float* pa = (float*)(dst + (long)kc * nr * (signs ? 2 : 1));
        float* pb = pa + groups * nr;
        var u = new byte[kc];
        var a = new float[kc / IntDot.GroupSize];
        var b = new float[kc / IntDot.GroupSize];
        int stride = group / IntDot.GroupSize;
        float shift = signs ? 128f : center;
        for (int j = 0; j < nr; j++)
        {
            if (j >= cols)
            {
                for (int s = 0; s < steps; s++)
                {
                    q[s * nr + j] = 0;
                    if (signs)
                    {
                        sg[s * nr + j] = 0;
                    }
                }

                for (int g = 0; g < groups; g++)
                {
                    pa[g * nr + j] = 0f;
                    pb[g * nr + j] = 0f;
                }

                continue;
            }

            fixed (byte* pu = u)
            fixed (float* fa = a, fb = b)
            {
                IntDot.Decode(fmt, w + j * rowBytes + kb / Quant.BlockSize(fmt) * Quant.BlockBytes(fmt), kc, pu, fa, fb);
            }

            for (int s = 0; s < steps; s++)
            {
                int mag = 0;
                int sgn = 0;
                for (int i = 0; i < 4; i++)
                {
                    int code = u[s * 4 + i];
                    int v = signs ? Math.Abs(code - 128) & 0xFF : flip ? (code - center) & 0xFF : code;
                    mag |= v << (8 * i);
                    sgn |= (code < 128 ? 0xFF : 0x01) << (8 * i);
                }

                q[s * nr + j] = mag;
                if (signs)
                {
                    sg[s * nr + j] = sgn;
                }
            }

            if (subScales)
            {
                // Q6_K blocks: 128 code bytes, 64 high-bit bytes, 16 int8 scales, f16 d.
                byte* blocks = w + j * rowBytes + kb / 256 * 210;
                for (int g = 0; g < groups; g++)
                {
                    ((int*)pb)[g * nr + j] = ((sbyte*)blocks)[g / 16 * 210 + 192 + g % 16];
                    pa[g * nr + j] = g < groups / 2 ? Quant.H(blocks + g / 8 * 210 + 208) : 0f;
                }

                continue;
            }

            for (int g = 0; g < groups; g++)
            {
                float m = a[g * stride];
                pa[g * nr + j] = m;
                pb[g * nr + j] = b[g * stride] + shift * m;
                Assert.True(layout != IntGemmChunkLayout.NoOffsets || pb[g * nr + j] == 0f, $"{fmt}: offset {pb[g * nr + j]} in a NoOffsets chunk");
            }
        }
    }

    /// <summary>
    /// The <c>neondot</c> tier has the <c>sdot</c> tile (#293): prompt-sized quantized matmuls take the integer GEMM there, and its
    /// chunks of codes up to 255 carry no sign bytes (the codes are stored as u - 128).
    /// </summary>
    [Fact]
    public void NeonDotHasTheSdotTile()
    {
        bool emulated = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT") == "1" && CpuIsa.Level == CpuIsaLevel.Vector128;
        Assert.SkipUnless(CpuIsa.UseNeonDot || emulated, "neither the neondot tier nor the x86 sdot emulation");
        Assert.True(IntGemm.UsesSdot);
        Assert.Equal(Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_GEMM") != "0", IntGemm.Enabled);
        Assert.True(IntGemm.NeedsSigns(smallCodes: false));
        Assert.False(IntGemm.NeedsSigns(smallCodes: true));
        Assert.Equal(IntGemm.BChunkBytes(IntGemm.KC, 32, signs: false), IntGemm.BChunkBytes(IntGemm.KC, 32, signs: true));
    }

    /// <summary>A fused bias + residual + activation epilogue on the integer GEMM equals the unfused ops on the same product.</summary>
    [Fact]
    public void Epilogue()
    {
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        const int K = 1024 + 64;
        const int N = 40;
        const int M = 37;
        var values = Kit.Rand(N * K, 42, 0.2f);
        var weights = new byte[DataType.Get("q8_0").ByteSize(K) * N];
        fixed (float* src = values)
        fixed (byte* dst = weights)
        {
            Quant.Quantize(WeightFormat.Q8_0, src, values.Length, dst);
        }

        var b = Kit.Rand(N, 43);
        var r = Kit.Rand(M * N, 44);
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, K);
        var rin = tg.InF("r", TestGraph.T, N);
        var w = tg.W("w", DataType.Get("q8_0"), new Shape(N, K), weights, zeroCopy: false);
        var bv = tg.WF("b", b, N);
        tg.B.Output("full", tg.B.Unary("Relu", tg.B.Add(rin, tg.B.Add(tg.B.MatMul(xin, w), bv))));
        tg.B.Output("plain", tg.B.MatMul(xin, w));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 64, intDot: true);
        Kit.Set(m, xin, Kit.Rand(M * K, 41));
        Kit.Set(m, rin, r);
        var p = Kit.P(M);
        m.Run(p);
        var plain = Kit.Out(m, "plain", p);
        Kit.AssertClose(plain.Select((v, i) => Math.Max(0f, v + b[i % N] + r[i])).ToArray(), Kit.Out(m, "full", p), 1e-5, 1e-6, "full");
    }

    /// <summary>Single-thread throughput of the integer tile on a cache-resident chunk; run with SHARPLIGHT_BENCH=1.</summary>
    [Fact]
    public void MicroKernel()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        int kc = IntGemm.KC;
        var cases = new List<(int Group, bool Signs, IntGemmChunkLayout Layout)>
        {
            (32, false, IntGemmChunkLayout.Offsets), (32, true, IntGemmChunkLayout.Offsets), (16, false, IntGemmChunkLayout.Offsets),
        };
        if (IntGemm.UsesSdot)
        {
            // #343: symmetric formats without the offset term (Q8_0, Q4_0, ...), Q6_K with int32 sub-block scales.
            cases.Add((32, true, IntGemmChunkLayout.NoOffsets));
            cases.Add((16, false, IntGemmChunkLayout.NoOffsets));
            cases.Add((16, false, IntGemmChunkLayout.SubScales));
        }

        foreach (var (group, signs, layout) in cases)
        {
            long aBytes = IntGemm.ATileBytes(kc, group);
            long bBytes = IntGemm.BChunkBytes(kc, group, signs);
            byte* a = (byte*)NativeMemory.AlignedAlloc((nuint)aBytes, 64);
            byte* b = (byte*)NativeMemory.AlignedAlloc((nuint)bBytes, 64);
            float* c = (float*)NativeMemory.AlignedAlloc((nuint)(IntGemm.MR * IntGemm.NR * 4), 64);
            var rng = new Random(3);
            for (long i = 0; i < aBytes; i++)
            {
                a[i] = (byte)rng.Next(64);
            }

            for (long i = 0; i < bBytes; i++)
            {
                b[i] = (byte)rng.Next(64);
            }

            var p = new IntGemm.Panels(a, kc, 0, b, kc, group, signs, layout);
            for (int i = 0; i < p.Groups * IntGemm.MR; i++)
            {
                p.Adx[i] = 0.01f;
                p.Ags[i] = 0.5f;
            }

            for (int i = 0; i < p.Groups * IntGemm.NR; i++)
            {
                p.Ba[i] = 0.02f;
                p.Bb[i] = -0.1f;
                if (layout == IntGemmChunkLayout.SubScales)
                {
                    ((int*)p.Bb)[i] = i % 64 - 32;
                }
            }

            int reps = 20000;
            double best = double.MaxValue;
            for (int round = 0; round < 5; round++)
            {
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                for (int r = 0; r < reps; r++)
                {
                    IntGemm.Tile(p, c, IntGemm.NR, r > 0);
                }

                best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }

            double ops = 2.0 * IntGemm.MR * IntGemm.NR * kc * reps;
            Console.Error.WriteLine($"int tile {IntGemm.MR}x{IntGemm.NR} kc={kc} group={group} signs={signs} {layout}: {ops / best / 1e9:F1} GOP/s single thread");
            NativeMemory.AlignedFree(a);
            NativeMemory.AlignedFree(b);
            NativeMemory.AlignedFree(c);
        }
    }

    /// <summary>
    /// Single-thread time of one MoE expert panel (#290): packing NR weight rows of K = 1536 per chunk (<see cref="IntGemm.PackB"/>)
    /// against the tiles of 48 items (12 tiles) over the same chunks; run with SHARPLIGHT_BENCH=1.
    /// </summary>
    [Fact]
    public void PanelPackVersusTiles()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        const int K = 1536;
        const int Tiles = 12;
        int nr = IntGemm.NR;
        foreach (var format in new[] { WeightFormat.Q8_0, WeightFormat.Q4_K })
        {
            var type = DataType.Get(format == WeightFormat.Q8_0 ? "q8_0" : "q4_k");
            long rowBytes = type.ByteSize(K);
            var values = Kit.Rand(nr * K, 5, 0.2f);
            var weights = new byte[rowBytes * nr];
            fixed (float* src = values)
            fixed (byte* dst = weights)
            {
                Quant.Quantize(format, src, values.Length, dst);
            }

            int group = IntGemm.GroupOf(format);
            bool signs = IntGemm.NeedsSigns(format is not WeightFormat.Q8_0);
            long aBytes = IntGemm.ATileBytes(K, group);
            byte* a = (byte*)NativeMemory.AlignedAlloc((nuint)(aBytes * Tiles), 64);
            byte* chunk = (byte*)NativeMemory.AlignedAlloc((nuint)IntGemm.BChunkBytes(IntGemm.KC, group, signs), 64);
            byte* scratch = (byte*)NativeMemory.AlignedAlloc((nuint)IntGemm.PackBScratchBytes(IntGemm.KC), 64);
            float* c = (float*)NativeMemory.AlignedAlloc((nuint)(Tiles * IntGemm.MR * nr * 4), 64);
            new Span<byte>(a, (int)(aBytes * Tiles)).Clear();
            int reps = 2000;
            double pack = double.MaxValue, tiles = double.MaxValue, decode = double.MaxValue;
            long slot = IntDot.DecodedBytes(IntGemm.KC);
            byte* du = (byte*)NativeMemory.AlignedAlloc((nuint)slot, 64);
            float* da = (float*)(du + IntGemm.KC);
            float* db = da + IntGemm.KC / IntDot.GroupSize;
            int bs = Quant.BlockSize(format);
            int bb = Quant.BlockBytes(format);
            fixed (byte* w = weights)
            {
                for (int round = 0; round < 5; round++)
                {
                    long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    for (int r = 0; r < reps; r++)
                    {
                        for (int kb = 0; kb < K; kb += IntGemm.KC)
                        {
                            IntGemm.PackB(format, w, rowBytes, nr, kb, IntGemm.KC, group, signs, chunk, scratch);
                        }
                    }

                    pack = Math.Min(pack, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                    t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    for (int r = 0; r < reps; r++)
                    {
                        for (int kb = 0; kb < K; kb += IntGemm.KC)
                        {
                            for (int j = 0; j < nr; j++)
                            {
                                IntDot.Decode(format, w + j * rowBytes + kb / bs * bb, IntGemm.KC, du, da, db);
                            }
                        }
                    }

                    decode = Math.Min(decode, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                    t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    for (int r = 0; r < reps; r++)
                    {
                        for (int kb = 0; kb < K; kb += IntGemm.KC)
                        {
                            for (int t = 0; t < Tiles; t++)
                            {
                                var p = new IntGemm.Panels(a + t * aBytes, K, kb, chunk, IntGemm.KC, group, signs);
                                IntGemm.Tile(p, c + t * IntGemm.MR * nr, nr, kb > 0);
                            }
                        }
                    }

                    tiles = Math.Min(tiles, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                }
            }

            Console.Error.WriteLine($"{format} panel {nr} x {K}, {Tiles} tiles, signs={signs}: PackB {pack / reps * 1e6:F2} us (decode alone {decode / reps * 1e6:F2} us), tiles {tiles / reps * 1e6:F2} us per panel");
            NativeMemory.AlignedFree(a);
            NativeMemory.AlignedFree(du);
            NativeMemory.AlignedFree(chunk);
            NativeMemory.AlignedFree(scratch);
            NativeMemory.AlignedFree(c);
        }
    }

    private static void Compare(WeightFormat format, byte[] weights, long rowBytes, int n, int k, float[] x, int m, float[] y, string label)
    {
        long qBytes = IntDot.RowBytes(k);
        byte* q = (byte*)NativeMemory.AlignedAlloc((nuint)qBytes, 64);
        byte* u = (byte*)NativeMemory.AlignedAlloc((nuint)k, 64);
        var a = new float[k / IntDot.GroupSize];
        var b = new float[k / IntDot.GroupSize];
        try
        {
            var row = IntDot.RowAt(q, k);
            for (int t = 0; t < m; t++)
            {
                fixed (float* px = &x[t * k])
                {
                    IntDot.Quantize(px, k, row);
                }

                for (int c = 0; c < n; c++)
                {
                    float expected;
                    double magnitude = 0;
                    fixed (byte* pw = weights)
                    fixed (float* pa = a, pb = b)
                    {
                        IntDot.Decode(format, pw + c * rowBytes, k, u, pa, pb);
                        expected = IntDot.Dot(CpuIsaLevel.Scalar, u, pa, pb, IntDot.HasSmallCodes(format), row, k);
                        for (int i = 0; i < k; i++)
                        {
                            double xv = Math.Abs((double)row.LaneScales[i / 4] * row.Q[i]);
                            magnitude += (Math.Abs((double)pa[i / 16] * u[i]) + Math.Abs(pb[i / 16])) * xv;
                        }
                    }

                    float actual = y[t * n + c];
                    Assert.True(Math.Abs(expected - actual) <= 1e-5 * magnitude + 1e-6,
                        $"{label} [{t}, {c}]: {actual} vs row dot {expected} (magnitude {magnitude})");
                }
            }
        }
        finally
        {
            NativeMemory.AlignedFree(q);
            NativeMemory.AlignedFree(u);
        }
    }
}
