using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Split-f16 GEMMs whose output feeds another split-f16 GEMM write it as block-split rows (one scale per 32 values) in their store or
/// split-K reduction, after the fused epilogue (a transformer / ConvNeXt MLP's GELU), and the reading GEMM applies the block scales per
/// K step (<c>SHARPLIGHT_GEMM_SPLIT_COPY</c>, #429; CUDA C++ and, #834, Vulkan on NVIDIA): against the CPU on the matvec, split-K and plain GEMM row counts, with the
/// GELU output also read by an elementwise op or a graph output (the store keeps its f32 rows), and the error against an f64 reference
/// at most the f32 SIMT GEMMs' (as <see cref="SplitHalfGemmTests"/>), for activations spanning 2^±20 within a row too. Under fast matrix precision
/// (#835) the rows are block-scaled (hi parts only) and the error stays at TF32's.
/// </summary>
public sealed class GemmSplitCopyTests
{
    [Theory]
    [InlineData(768, 3072, false, false)]
    [InlineData(96, 384, false, false)]
    [InlineData(384, 1536, false, false)]
    [InlineData(192, 768, true, false)]
    [InlineData(96, 384, false, true)]
    public void MlpAgainstCpu(int width, int hidden, bool keepHidden, bool elementwiseReader)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, width);
        var h = tg.B.Unary("Gelu", tg.B.Add(tg.B.MatMul(x, tg.Const("w1", Rnd.F((long)hidden * width, 2, 0.05f), hidden, width)),
            tg.Const("b1", Rnd.F(hidden, 3, 0.5f), hidden)));
        tg.B.Output("y", tg.B.MatMul(h, tg.Const("w2", Rnd.F((long)width * hidden, 4, 0.03f), width, hidden)));
        if (keepHidden)
        {
            tg.B.Output("h", h);
        }

        if (elementwiseReader)
        {
            tg.B.Output("s", tg.B.Mul(h, h));
        }

        var g = tg.B.Build();
        Step Rows(int t) => new(t, 0, (x, Rnd.F((long)t * width, 1 + t)));
        Diff.Check("GemmSplitCopy.mlp", g, [Rows(4), Rows(300), Rows(1576)], atol: 1e-4, rtol: 1e-4, maxTokens: 1576,
            what: $"{width}->{hidden}->{width} keepHidden={keepHidden} mul={elementwiseReader}");
    }

    /// <summary>
    /// Two chained f32-weight matmuls (the first one's output, read through a ReLU epilogue, is the second one's block-split x):
    /// relative RMS error of the whole chain against f64 at most that of the f32 SIMT GEMMs, or <see cref="SplitFloor"/>.
    /// </summary>
    [Theory]
    [InlineData(1576, 768, 3072, false)]
    [InlineData(1000, 384, 1536, false)]
    [InlineData(197, 768, 3072, false)]
    [InlineData(1024, 768, 3072, true)]
    public void ChainErrorAtMostF32(int rows, int width, int hidden, bool wideRange)
    {
        Gpu.Require();
        var x = Rnd.F((long)rows * width, 1, 1f);
        var w1 = Rnd.F((long)hidden * width, 2, 0.05f);
        var w2 = Rnd.F((long)width * hidden, 3, 0.03f);
        if (wideRange)
        {
            // First-layer weights scaled by 2^e with e in [-20, 20] per output column: each hidden row spans 2^±20.
            var rng = new Random(5);
            for (int j = 0; j < hidden; j++)
            {
                int e = rng.Next(-20, 21);
                for (int i = 0; i < width; i++)
                {
                    w1[(long)j * width + i] = MathF.ScaleB(w1[(long)j * width + i], e);
                }
            }
        }

        var hRef = Product(x, w1, rows, width, hidden);
        for (long i = 0; i < hRef.Length; i++)
        {
            hRef[i] = Math.Max(hRef[i], 0);
        }

        var expected = Product(hRef, w2, rows, hidden, width);
        double strict = RelativeRms(Run(x, w1, w2, rows, width, hidden, split: false), expected);
        var result = Run(x, w1, w2, rows, width, hidden, split: true);
        double split = RelativeRms(result, expected);
        TestContext.Current.TestOutputHelper?.WriteLine($"[{rows} x {width}] -> {hidden} -> {width}{(wideRange ? " wide" : "")}: relative rms f32 SIMT {strict:E2}, split-f16 {split:E2}");
        Assert.True(split <= Math.Max(strict * 1.1, SplitFloor), $"split-f16 {split:E2} vs f32 SIMT {strict:E2}");
        Assert.All(result, v => Assert.True(float.IsFinite(v)));
    }

    /// <summary>The relative RMS error floor of the split-f16 GEMM's f32 step sums (see <see cref="SplitHalfGemmTests"/>), here over two GEMMs.</summary>
    private const double SplitFloor = 4e-7;

    /// <summary>
    /// Fast matrix precision (#835): the single-product GEMM writes its biased ReLU output as block-scaled rows (hi parts, one scale per 32
    /// values) for the next one, from its store or split-K reduction. The chain's relative RMS error against f64 stays at TF32's (inputs and
    /// the hidden rows rounded to 11 significant bits, as <c>SplitHalfGemmTests.FastPrecisionErrorLikeTf32</c> checks for one GEMM), also for
    /// hidden rows spanning 2^±20, on store, split-K, 32- and 64-value K steps of the reader and the matvec rows.
    /// </summary>
    [Theory]
    [InlineData(1568, 384, 1536, false)]
    [InlineData(392, 768, 3072, false)]
    [InlineData(1000, 96, 384, false)]
    [InlineData(600, 160, 480, false)]
    [InlineData(197, 768, 3072, false)]
    [InlineData(8, 384, 1536, false)]
    [InlineData(1024, 768, 3072, true)]
    public void FastChainErrorLikeTf32(int rows, int width, int hidden, bool wideRange)
    {
        Gpu.Require();
        var x = Rnd.F((long)rows * width, 1, 1f);
        var w1 = Rnd.F((long)hidden * width, 2, 0.05f);
        var b1 = Rnd.F(hidden, 4, 0.5f);
        var w2 = Rnd.F((long)width * hidden, 3, 0.03f);
        if (wideRange)
        {
            var rng = new Random(5);
            for (int j = 0; j < hidden; j++)
            {
                int e = rng.Next(-20, 21);
                b1[j] = MathF.ScaleB(b1[j], e);
                for (int i = 0; i < width; i++)
                {
                    w1[(long)j * width + i] = MathF.ScaleB(w1[(long)j * width + i], e);
                }
            }
        }

        double[] Chain(Func<float, float> round)
        {
            var h = Product(x.Select(round).ToArray(), w1.Select(round).ToArray(), rows, width, hidden);
            for (long i = 0; i < h.Length; i++)
            {
                h[i] = Math.Max(h[i] + b1[i % hidden], 0);
            }

            return Product(h.Select(v => (double)round((float)v)).ToArray(), w2.Select(round).ToArray(), rows, hidden, width);
        }

        var expected = Chain(v => v);
        double tf32 = RelativeRms(Chain(Tf32).Select(v => (float)v).ToArray(), expected);
        var result = Run(x, w1, w2, rows, width, hidden, split: true, MatrixPrecision.Fast, b1);
        double fast = RelativeRms(result, expected);
        TestContext.Current.TestOutputHelper?.WriteLine($"[{rows} x {width}] -> {hidden} -> {width}{(wideRange ? " wide" : "")}: relative rms fast {fast:E2}, TF32 inputs {tf32:E2}");
        Assert.All(result, v => Assert.True(float.IsFinite(v)));
        Assert.True(fast < 5e-4, $"fast {fast:E2}");
        Assert.True(fast <= tf32 * 1.5, $"fast {fast:E2} vs TF32 inputs {tf32:E2}");
    }

    /// <summary>v rounded to TF32 (11 significant bits, nearest even).</summary>
    private static float Tf32(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        return BitConverter.UInt32BitsToSingle((bits + 0xFFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u);
    }

    private static float[] Run(float[] x, float[] w1, float[] w2, int rows, int width, int hidden, bool split,
        MatrixPrecision precision = MatrixPrecision.Strict, float[]? b1 = null)
    {
        var tg = new TG();
        var xi = tg.InF("x", TG.T, width);
        var p1 = tg.B.MatMul(xi, tg.Const("w1", w1, hidden, width));
        var h = tg.B.Unary("Relu", b1 is null ? p1 : tg.B.Add(p1, tg.Const("b1", b1, hidden)));
        tg.B.Output("y", tg.B.MatMul(h, tg.Const("w2", w2, width, hidden)));
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = rows, SplitHalfMatMul = split, MatrixPrecision = precision },
            DeviceReserveBytes = 0,
        });
        model.SetInput(xi, MemoryMarshal.AsBytes(x.AsSpan()));
        var p = new RunParameters();
        p.Symbols["T"] = rows;
        model.Run(p);
        var y = new float[(long)rows * width];
        model.GetOutput<float>("y", y);
        return y;
    }

    private static double[] Product(float[] x, float[] w, int rows, int k, int n)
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

    private static double[] Product(double[] x, float[] w, int rows, int k, int n)
    {
        var y = new double[(long)rows * n];
        Parallel.For(0, rows, t =>
        {
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int i = 0; i < k; i++)
                {
                    s += x[(long)t * k + i] * w[(long)j * k + i];
                }

                y[(long)t * n + j] = s;
            }
        });
        return y;
    }

    private static double RelativeRms(float[] actual, double[] expected)
    {
        double e = 0, r = 0;
        for (long i = 0; i < expected.Length; i++)
        {
            e += (actual[i] - expected[i]) * (actual[i] - expected[i]);
            r += expected[i] * expected[i];
        }

        return Math.Sqrt(e / r);
    }
}
