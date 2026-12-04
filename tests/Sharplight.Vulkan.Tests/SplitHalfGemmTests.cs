using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The split-f16 tensor-core GEMM (<see cref="CompileOptions.SplitHalfMatMul"/>, the strict-precision default for f32 weights):
/// its error against an f64 reference is at most that of the f32 SIMT GEMM (or the rounding floor of its f32 step sums, see
/// <see cref="SplitFloor"/>), for values far outside f16's range too, and far below single f16 products (reduced precision).
/// </summary>
public sealed class SplitHalfGemmTests
{
    /// <summary>
    /// Relative RMS error the split-f16 GEMM may always reach, whatever the f32 SIMT GEMM's: the rounding of its f32 sums of
    /// 32-value K steps. Blackwell's tensor cores accumulate the steps' f16 products round-to-nearest (about 1.5e-7 on these shapes);
    /// Ada's (RTX 4090) align them to the largest term and truncate, which a CPU model of that accumulator puts at 1.7e-7 (24 kept
    /// bits) to 2.5e-7 (23 bits) independent of K, and the 4090 measures 1.4e-7 to 2.2e-7. At small K (384) or on the wide-range
    /// case the f32 SIMT GEMM's own error (1.2e-7 to 1.8e-7) is then below that, so "at most f32" holds only up to this floor. It
    /// stays three orders of magnitude below single f16 products (2.6e-4) and dropped lo parts (the fast precision's 2.6e-4).
    /// </summary>
    private const double SplitFloor = 3e-7;

    /// <summary>
    /// Encoder-like shapes (weights ~0.03, activations ~1), shapes off the tile grid (split-K, partial tiles), and value
    /// ranges f16 cannot hold: activations up to 1e6, weights around 1e-7, rows spanning 2^±20.
    /// </summary>
    [Theory]
    [InlineData(1024, 768, 2048, 0.03f, 1f, false)]
    [InlineData(1000, 384, 1536, 0.03f, 1f, false)]
    [InlineData(1576, 3072, 768, 0.03f, 1f, false)]
    [InlineData(197, 768, 2304, 0.03f, 1f, false)]
    [InlineData(300, 96, 200, 1f, 1f, false)]
    [InlineData(1024, 768, 1024, 1e-7f, 1e6f, false)]
    [InlineData(1024, 768, 1024, 1e3f, 1e-6f, false)]
    [InlineData(1024, 768, 1024, 0.03f, 1f, true)]
    public void ErrorAtMostF32(int rows, int k, int n, float weightScale, float activationScale, bool wideRange)
    {
        Gpu.Require();
        var x = Rnd.F((long)rows * k, 1, activationScale);
        var w = Rnd.F((long)n * k, 2, weightScale);
        if (wideRange)
        {
            // Every value scaled by 2^e with e in [-20, 20], and a zero row.
            var rng = new Random(3);
            for (long i = 0; i < x.Length; i++)
            {
                x[i] = MathF.ScaleB(x[i], rng.Next(-20, 21));
            }

            for (long i = 0; i < w.Length; i++)
            {
                w[i] = MathF.ScaleB(w[i], rng.Next(-20, 21));
            }

            Array.Clear(x, 0, k);
        }

        var expected = Reference(x, w, rows, k, n);
        double strict = RelativeRms(Run(x, w, rows, k, n, split: false, reduced: false), expected);
        var splitResult = Run(x, w, rows, k, n, split: true, reduced: false);
        double split = RelativeRms(splitResult, expected);
        double reduced = RelativeRms(Run(x, w, rows, k, n, split: false, reduced: true), expected);
        TestContext.Current.TestOutputHelper?.WriteLine($"[{rows} x {k}] x [{k} -> {n}] w~{weightScale} x~{activationScale}{(wideRange ? " wide" : "")}: relative rms f32 SIMT {strict:E2}, split-f16 {split:E2}, f16 {reduced:E2}");
        Assert.True(strict < 1e-6, $"strict {strict:E2}");
        Assert.True(split <= Math.Max(strict * 1.1, SplitFloor), $"split-f16 {split:E2} vs f32 SIMT {strict:E2} (floor {SplitFloor:E2})");
        Assert.All(splitResult, v => Assert.True(float.IsFinite(v)));
        if (wideRange)
        {
            Assert.All(splitResult.AsSpan(0, n).ToArray(), v => Assert.Equal(0f, v));
        }
    }

    /// <summary>
    /// Fast matrix precision (<see cref="MatrixPrecision.Fast"/>): one f16 product of row-scaled inputs per multiply-add. Its
    /// error is that of rounding both inputs to 11 significant bits (TF32's class, about 2e-4 relative RMS), on the ranges
    /// plain f16 products cannot hold too.
    /// </summary>
    [Theory]
    [InlineData(1024, 768, 2048, 0.03f, 1f, false)]
    [InlineData(1000, 384, 1536, 0.03f, 1f, false)]
    [InlineData(197, 768, 2304, 0.03f, 1f, false)]
    [InlineData(300, 96, 200, 1f, 1f, false)]
    [InlineData(1024, 768, 1024, 1e-7f, 1e6f, false)]
    [InlineData(1024, 768, 1024, 1e3f, 1e-6f, false)]
    [InlineData(1024, 768, 1024, 0.03f, 1f, true)]
    public void FastPrecisionErrorLikeTf32(int rows, int k, int n, float weightScale, float activationScale, bool wideRange)
    {
        Gpu.Require();
        var x = Rnd.F((long)rows * k, 1, activationScale);
        var w = Rnd.F((long)n * k, 2, weightScale);
        if (wideRange)
        {
            var rng = new Random(3);
            for (long i = 0; i < x.Length; i++)
            {
                x[i] = MathF.ScaleB(x[i], rng.Next(-20, 21));
            }
        }

        var expected = Reference(x, w, rows, k, n);
        var fastResult = Run(x, w, rows, k, n, split: true, reduced: false, MatrixPrecision.Fast);
        double fast = RelativeRms(fastResult, expected);
        double tf32 = RelativeRms(Tf32Reference(x, w, rows, k, n), expected);
        TestContext.Current.TestOutputHelper?.WriteLine($"[{rows} x {k}] x [{k} -> {n}] w~{weightScale} x~{activationScale}{(wideRange ? " wide" : "")}: relative rms fast {fast:E2}, TF32 inputs {tf32:E2}");
        Assert.All(fastResult, v => Assert.True(float.IsFinite(v)));
        Assert.True(fast < 5e-4, $"fast {fast:E2}");
        Assert.True(fast <= tf32 * 1.5, $"fast {fast:E2} vs TF32 inputs {tf32:E2}");
    }

    /// <summary>
    /// Reduced precision (<see cref="MatrixPrecision.Reduced"/>) on constant f32 weights takes fast precision's single scaled product
    /// on devices with f16 matrix products (#905): the same TF32-class error, also on ranges plain f16 products cannot hold, and on
    /// small grids (196 rows, convnext-tiny's stage 3 at batch 1) that used to run the f32 SIMT GEMM.
    /// </summary>
    [Theory]
    [InlineData(196, 384, 1536, 0.03f, 1f, false)]
    [InlineData(196, 1536, 384, 0.03f, 1f, false)]
    [InlineData(1000, 384, 1536, 0.03f, 1f, false)]
    [InlineData(1024, 768, 1024, 1e-7f, 1e6f, false)]
    [InlineData(1024, 768, 1024, 0.03f, 1f, true)]
    public void ReducedPrecisionErrorLikeFast(int rows, int k, int n, float weightScale, float activationScale, bool wideRange)
    {
        Gpu.Require();
        var x = Rnd.F((long)rows * k, 1, activationScale);
        var w = Rnd.F((long)n * k, 2, weightScale);
        if (wideRange)
        {
            var rng = new Random(3);
            for (long i = 0; i < x.Length; i++)
            {
                x[i] = MathF.ScaleB(x[i], rng.Next(-20, 21));
            }
        }

        var expected = Reference(x, w, rows, k, n);
        var reducedResult = Run(x, w, rows, k, n, split: true, reduced: true);
        double reduced = RelativeRms(reducedResult, expected);
        double tf32 = RelativeRms(Tf32Reference(x, w, rows, k, n), expected);
        TestContext.Current.TestOutputHelper?.WriteLine($"[{rows} x {k}] x [{k} -> {n}] w~{weightScale} x~{activationScale}{(wideRange ? " wide" : "")}: relative rms reduced {reduced:E2}, TF32 inputs {tf32:E2}");
        Assert.All(reducedResult, v => Assert.True(float.IsFinite(v)));
        Assert.True(reduced < 5e-4, $"reduced {reduced:E2}");
        Assert.True(reduced <= tf32 * 1.5, $"reduced {reduced:E2} vs TF32 inputs {tf32:E2}");
    }

    /// <summary>
    /// Full matrix precision (<see cref="MatrixPrecision.Full"/>) with f16 / bf16 weights: only the activations are split, and the error is
    /// that of the f32 SIMT GEMM, where the default precision rounds the activations to f16. Shapes on and off the tile grid, batches
    /// below the GEMM (matvecs), small grids (f32 SIMT GEMM), K off the 32-value blocks, and activations outside f16's range.
    /// </summary>
    [Theory]
    [InlineData("f16", 1024, 768, 2048, 1f, false)]
    [InlineData("f16", 1000, 384, 1536, 1f, false)]
    [InlineData("f16", 1576, 3072, 768, 1f, false)]
    [InlineData("f16", 197, 768, 2304, 1f, false)]
    [InlineData("f16", 33, 896, 4864, 1f, false)]
    [InlineData("f16", 20, 896, 4864, 1f, false)]
    [InlineData("f16", 9, 896, 896, 1f, false)]
    [InlineData("f16", 24, 1024, 12288, 1f, false)]
    [InlineData("f16", 40, 1024, 12288, 1f, false)]
    [InlineData("bf16", 40, 1024, 12288, 1f, false)]
    [InlineData("f16", 8, 896, 4864, 1f, false)]
    [InlineData("f16", 1, 896, 4864, 1f, false)]
    [InlineData("f16", 300, 104, 200, 1f, false)]
    [InlineData("f16", 1024, 768, 1024, 1e6f, false)]
    [InlineData("f16", 1024, 768, 1024, 1e-6f, false)]
    [InlineData("f16", 1024, 768, 1024, 1f, true)]
    [InlineData("bf16", 1024, 768, 2048, 1f, false)]
    [InlineData("bf16", 197, 768, 2304, 1f, false)]
    [InlineData("bf16", 33, 896, 4864, 1f, false)]
    public void FullPrecisionHalfWeights(string type, int rows, int k, int n, float activationScale, bool wideRange)
    {
        Gpu.Require();
        var x = Rnd.F((long)rows * k, 1, activationScale);
        if (wideRange)
        {
            var rng = new Random(3);
            for (long i = 0; i < x.Length; i++)
            {
                x[i] = MathF.ScaleB(x[i], rng.Next(-20, 21));
            }

            Array.Clear(x, 0, k);
        }

        var weightType = DataType.Get(type);
        var halves = new byte[(long)n * k * 2];
        var w = Rnd.F((long)n * k, 2, 0.03f);
        for (long i = 0; i < w.Length; i++)
        {
            if (type == "f16")
            {
                var h = (Half)w[i];
                BitConverter.TryWriteBytes(halves.AsSpan((int)(i * 2)), h);
                w[i] = (float)h;
            }
            else
            {
                uint bits = (BitConverter.SingleToUInt32Bits(w[i]) + 0x8000u) & 0xFFFF0000u;
                BitConverter.TryWriteBytes(halves.AsSpan((int)(i * 2)), (ushort)(bits >> 16));
                w[i] = BitConverter.UInt32BitsToSingle(bits);
            }
        }

        var expected = Reference(x, w, rows, k, n);
        var full = Run(x, halves, weightType, rows, k, n, MatrixPrecision.Full);
        double simt = RelativeRms(Run(x, halves, weightType, rows, k, n, MatrixPrecision.Full, split: false), expected);
        double error = RelativeRms(full, expected);
        double strict = RelativeRms(Run(x, halves, weightType, rows, k, n, MatrixPrecision.Strict), expected);
        TestContext.Current.TestOutputHelper?.WriteLine($"{type} [{rows} x {k}] x [{k} -> {n}] x~{activationScale}{(wideRange ? " wide" : "")}: relative rms f32 kernels {simt:E2}, full {error:E2}, default {strict:E2}");
        Assert.All(full, v => Assert.True(float.IsFinite(v)));
        Assert.True(simt < 1e-6, $"f32 kernels {simt:E2}");
        Assert.True(error <= Math.Max(simt * 1.1, SplitFloor), $"full {error:E2} vs f32 kernels {simt:E2} (floor {SplitFloor:E2})");
        if (wideRange)
        {
            Assert.All(full.AsSpan(0, n).ToArray(), v => Assert.Equal(0f, v));
        }
    }

    /// <summary>
    /// The fused forms of f16 matmuls under full precision: a gated FFN (dual gate / up, whose down projection otherwise reads the pair's
    /// f16 copy) and biased q / k / v projections of one norm, against the same graph on f32 copies of the weights.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Full, 1)]
    [InlineData(MatrixPrecision.Full, 12)]
    [InlineData(MatrixPrecision.Full, 40)]
    [InlineData(MatrixPrecision.Full, 700)]
    [InlineData(MatrixPrecision.Strict, 700)]
    public void FullPrecisionFusedHalfWeights(MatrixPrecision precision, int rows)
    {
        Gpu.Require();
        const int K = 1024;
        const int F = 4096;
        var rng = new Random(5);
        var x = Rnd.F((long)rows * K, 1, 1f);
        float[] W(long n, long k)
            => [.. Enumerable.Range(0, (int)(n * k)).Select(_ => (float)(Half)((float)(rng.NextDouble() - 0.5) * 0.06f))];
        float[][] weights = [W(F, K), W(F, K), W(K, F), W(K, K), W(256, K), W(256, K)];
        (long N, long K)[] shapes = [(F, K), (F, K), (K, F), (K, K), (256, K), (256, K)];
        var bias = Rnd.F(K, 9, 0.1f);
        float[] Graph(bool half)
        {
            var tg = new TG();
            var xi = tg.InF("x", TG.T, K);
            var h = tg.B.RmsNorm(xi, tg.Const("norm", [.. Enumerable.Repeat(1.1f, K)], K), 1e-5f);
            Value Weight(int i)
                => half ? tg.W("w" + i, DataType.F16, new Shape(shapes[i].N, shapes[i].K), MemoryMarshal.AsBytes(weights[i].Select(v => (Half)v).ToArray().AsSpan()).ToArray())
                    : tg.WF("w" + i, weights[i], shapes[i].N, shapes[i].K);
            var ffn = tg.B.MatMul(tg.B.Mul(tg.B.Silu(tg.B.MatMul(h, Weight(0))), tg.B.MatMul(h, Weight(1))), Weight(2));
            var q = tg.B.Add(tg.B.MatMul(h, Weight(3)), tg.Const("bias", bias, K));
            var kv = tg.B.Concat(1, tg.B.MatMul(h, Weight(4)), tg.B.MatMul(h, Weight(5)));
            tg.B.Output("y", tg.B.Concat(1, ffn, q, kv));
            return Execute(tg, xi, x, rows, 2 * K + 512, new CompileOptions { MaxTokens = rows, MatrixPrecision = half ? precision : MatrixPrecision.Strict });
        }

        var expected = Graph(half: false);
        double error = RelativeRms(Graph(half: true), [.. expected.Select(v => (double)v)]);
        TestContext.Current.TestOutputHelper?.WriteLine($"{precision} {rows} rows: relative rms {error:E2} from f32 weights");
        Assert.True(precision == MatrixPrecision.Full ? error < 1e-6 : error < 1e-3, $"{error:E2}");
    }

    /// <summary>
    /// Matmuls on f16 / bf16 weights marked <see cref="StandardOps.F32ActivationsAttribute"/> (#420) at the default precision run the
    /// split-f16 GEMM on whole weights (SPLIT_W16) instead of the f32 SIMT GEMM, f32-accurate: a gated FFN (dual gate / up, down projection)
    /// and a biased projection. By intent, CUDA's hand-written f16 GEMM still serves them from its rows on (K % 64 == 0, 65+ rows; a
    /// row-ranged f16 copy of x, so range is kept, precision is the unmarked GEMMs'). With reduced precision allowed the mark is ignored.
    /// </summary>
    [Theory]
    [InlineData("f16", 1, 1024, 4096, false)]
    [InlineData("f16", 40, 1024, 4096, false)]
    [InlineData("bf16", 40, 1024, 4096, false)]
    [InlineData("f16", 700, 992, 4064, false)]
    [InlineData("bf16", 700, 992, 4064, false)]
    [InlineData("f16", 700, 1024, 4096, false)]
    [InlineData("f16", 700, 1024, 4096, true)]
    public void MarkedHalfWeights(string type, int rows, int k, int f, bool reduced)
    {
        Gpu.Require();
        var weightType = DataType.Get(type);
        var rng = new Random(7);
        var x = Rnd.F((long)rows * k, 1, 1f);
        float Round(float v)
            => type == "f16" ? (float)(Half)v : BitConverter.UInt32BitsToSingle((BitConverter.SingleToUInt32Bits(v) + 0x8000u) & 0xFFFF0000u);
        byte[] Bytes(float[] values)
            => type == "f16" ? MemoryMarshal.AsBytes(values.Select(v => (Half)v).ToArray().AsSpan()).ToArray()
                : MemoryMarshal.AsBytes(values.Select(v => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16)).ToArray().AsSpan()).ToArray();
        float[] W(long n, long kk)
            => [.. Enumerable.Range(0, (int)(n * kk)).Select(_ => Round((float)(rng.NextDouble() - 0.5) * 0.06f))];
        (long N, long K)[] shapes = [(f, k), (f, k), (k, f), (k, k)];
        float[][] weights = [.. shapes.Select(s => W(s.N, s.K))];
        var bias = Rnd.F(k, 9, 0.1f);
        float[] Graph(bool half, bool marked)
        {
            var tg = new TG();
            tg.B.F32MatMulActivations = marked;
            var xi = tg.InF("x", TG.T, k);
            var h = tg.B.RmsNorm(xi, tg.Const("norm", [.. Enumerable.Repeat(1.1f, k)], k), 1e-5f);
            Value Weight(int i)
                => half ? tg.W("w" + i, weightType, new Shape(shapes[i].N, shapes[i].K), Bytes(weights[i]))
                    : tg.WF("w" + i, weights[i], shapes[i].N, shapes[i].K);
            var ffn = tg.B.MatMul(tg.B.Mul(tg.B.Silu(tg.B.MatMul(h, Weight(0))), tg.B.MatMul(h, Weight(1))), Weight(2));
            var q = tg.B.Add(tg.B.MatMul(h, Weight(3)), tg.Const("bias", bias, k));
            tg.B.Output("y", tg.B.Concat(1, ffn, q));
            return Execute(tg, xi, x, rows, 2 * k, new CompileOptions { MaxTokens = rows, MatrixPrecision = (half && reduced) ? MatrixPrecision.Reduced : MatrixPrecision.Strict });
        }

        var expected = Graph(half: false, marked: false);
        double marked = RelativeRms(Graph(half: true, marked: true), [.. expected.Select(v => (double)v)]);
        double plain = RelativeRms(Graph(half: true, marked: false), [.. expected.Select(v => (double)v)]);
        TestContext.Current.TestOutputHelper?.WriteLine($"{type} {rows} rows [{k}, {f}]{(reduced ? " reduced" : "")}: relative rms marked {marked:E2}, unmarked {plain:E2} from f32 weights");
        bool nativeF16 = TestSwitches.Provider == "cuda" && k % 64 == 0 && f % 64 == 0 && rows > 64;
        if (reduced || nativeF16)
        {
            Assert.True(marked < 1e-3, $"{marked:E2}");
        }
        else
        {
            Assert.True(marked < 1e-6, $"{marked:E2}");
        }
    }

    /// <summary>Expert products on f16 weights under full precision run the f32 kernels (<c>MatMulId</c>).</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(300)]
    public void FullPrecisionExperts(int rows)
    {
        Gpu.Require();
        const int E = 8;
        const int N = 256;
        const int K = 512;
        var x = Rnd.F((long)rows * K, 1, 1f);
        var w = new float[E * N * K];
        var halves = new Half[w.Length];
        var random = Rnd.F(w.Length, 2, 0.03f);
        for (int i = 0; i < w.Length; i++)
        {
            halves[i] = (Half)random[i];
            w[i] = (float)halves[i];
        }

        var ids = Enumerable.Range(0, rows).Select(t => (t * 5 + 3) % E).ToArray();
        double Error(MatrixPrecision precision)
        {
            var tg = new TG();
            var xi = tg.InF("x", TG.T, K);
            var idsValue = tg.In("ids", DataType.I32, TG.T, 1);
            var wi = tg.W("w", DataType.F16, new Shape(E, N, K), MemoryMarshal.AsBytes(halves.AsSpan()).ToArray());
            tg.B.Output("y", tg.B.Emit1("MatMulId", [xi, wi, idsValue]));
            var y = Execute(tg, xi, x, rows, N, new CompileOptions { MaxTokens = rows, MatrixPrecision = precision }, (idsValue, ids));
            double diff = 0;
            double norm = 0;
            for (int t = 0; t < rows; t++)
            {
                for (int j = 0; j < N; j++)
                {
                    double s = 0;
                    for (int i = 0; i < K; i++)
                    {
                        s += (double)x[(long)t * K + i] * w[((long)ids[t] * N + j) * K + i];
                    }

                    diff += (y[(long)t * N + j] - s) * (y[(long)t * N + j] - s);
                    norm += s * s;
                }
            }

            return Math.Sqrt(diff / norm);
        }

        double full = Error(MatrixPrecision.Full);
        TestContext.Current.TestOutputHelper?.WriteLine($"{rows} rows: full {full:E2}, default {Error(MatrixPrecision.Strict):E2}");
        Assert.True(full < 1e-6, $"{full:E2}");
    }

    private static float[] Run(float[] x, byte[] w, DataType type, int rows, int k, int n, MatrixPrecision precision, bool split = true)
    {
        var tg = new TG();
        var xi = tg.InF("x", TG.T, k);
        var wi = tg.B.Constant("w", type, new Shape(n, k), w);
        tg.B.Output("y", tg.B.MatMul(xi, wi));
        return Execute(tg, xi, x, rows, n, new CompileOptions { MaxTokens = rows, SplitHalfMatMul = split, MatrixPrecision = precision });
    }

    private static float[] Execute(TG tg, Value xi, float[] x, int rows, int n, CompileOptions options, (Value Value, int[] Data)? ids = null)
    {
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = options,
            DeviceReserveBytes = 0,
        });
        model.SetInput(xi, MemoryMarshal.AsBytes(x.AsSpan()));
        if (ids is { } extra)
        {
            model.SetInput(extra.Value, MemoryMarshal.AsBytes(extra.Data.AsSpan()));
        }

        var p = new RunParameters();
        p.Symbols["T"] = rows;
        model.Run(p);
        var y = new float[(long)rows * n];
        model.GetOutput<float>("y", y);
        return y;
    }

    private static float[] Run(float[] x, float[] w, int rows, int k, int n, bool split, bool reduced, MatrixPrecision precision = MatrixPrecision.Strict)
    {
        var tg = new TG();
        var xi = tg.InF("x", TG.T, k);
        var wi = tg.Const("w", w, n, k);
        tg.B.Output("y", tg.B.MatMul(xi, wi));
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = rows, SplitHalfMatMul = split, MatrixPrecision = reduced ? MatrixPrecision.Reduced : precision },
            DeviceReserveBytes = 0,
        });
        model.SetInput(xi, MemoryMarshal.AsBytes(x.AsSpan()));
        var p = new RunParameters();
        p.Symbols["T"] = rows;
        model.Run(p);
        var y = new float[(long)rows * n];
        model.GetOutput<float>("y", y);
        return y;
    }

    private static double[] Reference(float[] x, float[] w, int rows, int k, int n)
    {
        var y = new double[(long)rows * n];
        Parallel.For(0, rows, t =>
        {
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int i = 0; i < k; i++)
                {
                    s += (double)x[(long)t * k + i] * w[(long)j * k + i];
                }

                y[(long)t * n + j] = s;
            }
        });
        return y;
    }

    /// <summary>The f64 product of x and w with both inputs rounded to TF32 (10 explicit mantissa bits, nearest even).</summary>
    private static float[] Tf32Reference(float[] x, float[] w, int rows, int k, int n)
    {
        static float Tf32(float v)
        {
            uint bits = BitConverter.SingleToUInt32Bits(v);
            return BitConverter.UInt32BitsToSingle((bits + 0xFFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u);
        }

        var exact = Reference([.. x.Select(Tf32)], [.. w.Select(Tf32)], rows, k, n);
        return [.. exact.Select(v => (float)v)];
    }

    private static double RelativeRms(float[] got, double[] expected)
    {
        double diff = 0;
        double norm = 0;
        for (long i = 0; i < got.Length; i++)
        {
            diff += (got[i] - expected[i]) * (got[i] - expected[i]);
            norm += expected[i] * expected[i];
        }

        return Math.Sqrt(diff / norm);
    }
}
