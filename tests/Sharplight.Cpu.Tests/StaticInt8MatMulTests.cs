using Sharplight.Graph;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Static int8 QDQ products (#1794): after Core <c>QuantizedProducts</c> a product of a static QDQ file is
/// <c>MatMul(Clip(Round(Div(x, s)), -128, 127), W₈) · (s · sₙ)</c>, usually followed by the file's output QuantizeLinear → DequantizeLinear
/// (<c>Mul(Clip(Round(Div(·, q))), q)</c>) and a bias. With integer dots the CPU runs each as one <see cref="DynamicInt8MatMulOp"/> that
/// quantizes x while packing, requantizes in its store and adds the bias, and gives bit for bit the values of the graph lowered without
/// integer dots (the f32 GEMM of the codes, then the separate elementwise ops); a fused GELU to within rounding. Covers a lone product with
/// requantization, bias and GELU (an MLP's first product), merged q / k / v (one scale over the merged product, then per Slice requantization
/// and bias), an output projection with residual, a product without requantization, activation codes at -128 (the low-code correction of
/// tiers without exact products), edge tiles in M and N and two K chunks.
/// </summary>
public class StaticInt8MatMulTests
{
    private const int K = 576;   // two K chunks of the integer GEMM (512 + 64)
    private const int N = 40;    // an edge panel
    private const float S = 0.03f;

    [Theory]
    [InlineData(1)]
    [InlineData(37)]
    [InlineData(200)]
    public void Matches_the_graph_without_integer_dots(int tokens)
    {
        var tg = new TestGraph();
        var b = tg.B;
        Value[] inputs = [tg.InF("x1", TestGraph.T, K), tg.InF("x2", TestGraph.T, K), tg.InF("x3", TestGraph.T, K), tg.InF("x4", TestGraph.T, K)];
        var rin = tg.InF("r", TestGraph.T, N);

        // An MLP's first product: requantize, bias, GELU.
        var fc1 = Requantize(b, b.MatMul(Dequantized(b, inputs[0], "1"), tg.WF("w1", QuantizedWeights(71), N, K)), 0.1f, "1");
        b.Output("fc1", b.Unary("Gelu", b.Add(ConstF(b, "b1", Kit.Rand(N, 72), N), fc1)));

        // q / k / v of one quantized x (merged by ProjectionMerge), each requantized with its own scale, two with a bias.
        var x2 = Dequantized(b, inputs[1], "2");
        for (int i = 0; i < 3; i++)
        {
            var part = Requantize(b, b.MatMul(x2, tg.WF($"w2_{i}", QuantizedWeights(73 + i), N, K)), 0.05f * (i + 1), $"2_{i}");
            b.Output($"qkv{i}", i == 1 ? part : b.Add(ConstF(b, $"b2_{i}", Kit.Rand(N, 76 + i), N), part));
        }

        // An output projection: requantize, bias, residual.
        var o = Requantize(b, b.MatMul(Dequantized(b, inputs[2], "3"), tg.WF("w3", QuantizedWeights(79), N, K)), 0.08f, "3");
        b.Output("o", b.Add(b.Add(ConstF(b, "b3", Kit.Rand(N, 80), N), o), rin));

        // A product without requantization (a classifier head), and a fake-quantized tensor no product reads.
        b.Output("head", b.Add(b.MatMul(Dequantized(b, inputs[3], "4"), tg.WF("w4", QuantizedWeights(81), N, K)), ConstF(b, "b4", Kit.Rand(N, 82), N)));
        b.Output("fq", Requantize(b, inputs[3], 0.02f, "5"));
        var optimized = Optimize(b.Build());
        Assert.Equal(4, optimized.Nodes.Count(n => n.Op.Name == "MatMul" && n.Inputs[1].Type == Tensors.DataType.Q8_0));   // q / k / v merged into one

        var xs = inputs.Select((_, i) => Kit.Rand(tokens * K, 85 + i, 3f)).ToArray();
        xs[0][0] = 7.5f;   // an outlier
        xs[1][tokens * K / 2] = -9f;   // codes -128 (x / s below -128)
        xs[1][0] = -4.2f;
        xs[2][K - 1] = -100f;
        var r = Kit.Rand(tokens * N, 89);
        var p = Kit.P(tokens);
        string[] outputs = ["fc1", "qkv0", "qkv1", "qkv2", "o", "head", "fq"];
        (float[][] Values, string[] Products, int FakeQuant) Run(bool intDot)
        {
            using var m = Kit.Compile(optimized, maxTokens: 256, intDot: intDot);
            for (int i = 0; i < inputs.Length; i++)
            {
                Kit.Set(m, optimized.Inputs.Single(v => v.Name == inputs[i].Name), xs[i]);
            }

            Kit.Set(m, optimized.Inputs.Single(v => v.Name == "r"), r);
            m.Run(p);
            var ops = m.Segments.OfType<CpuCompiledSegment>().Single().Ops;
            return (outputs.Select(o => Kit.Out(m, o, p)).ToArray(), ops.OfType<DynamicInt8MatMulOp>().Select(o => o.Name).Order(StringComparer.Ordinal).ToArray(),
                ops.OfType<FakeQuantOp>().Count());
        }

        var (expected, unfused, _) = Run(intDot: false);
        var (actual, fused, fakeQuant) = Run(intDot: true);
        Assert.Empty(unfused);
        if (IntGemm.Enabled)
        {
            Assert.Equal(
                [$"MatMul.StaticInt8 {3 * N}x{K}+Scale+QDQ+Bias", $"MatMul.StaticInt8 {N}x{K}+Scale+Bias", $"MatMul.StaticInt8 {N}x{K}+Scale+QDQ+Bias+Add",
                    $"MatMul.StaticInt8 {N}x{K}+Scale+QDQ+Bias+Gelu"],
                fused);
            Assert.Equal(1, fakeQuant);   // only the tensor no product reads
        }

        // The fused GELU runs over the stored tiles (the tail lanes of a tile row as a padded vector), the Gelu op over the whole tensor.
        Kit.AssertClose(expected[0], actual[0], 1e-6, 1e-6, outputs[0]);
        for (int i = 1; i < outputs.Length; i++)
        {
            Assert.True(expected[i].AsSpan().SequenceEqual(actual[i]), $"{outputs[i]} differs from the graph without integer dots");
        }
    }

    /// <summary>
    /// <see cref="FakeQuantOp"/> gives the values of the separate Div, Round, Clip and Mul, ties rounded to even, for a vector body and a
    /// tail; with and without the dequantizing Mul.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(29)]
    public void Fake_quantization_in_one_pass(int tokens)
    {
        const int C = 45;
        const float Q = 0.25f;
        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, C);
        var q = ConstF(b, "q", [Q], 1);
        var codes = b.Emit1("Clip", [b.Unary("Round", b.Binary("Div", xin, q))], Attributes.From(("min", -8f), ("max", 7f)));
        b.Output("codes", codes);
        var yin = tg.InF("y", TestGraph.T, C);
        var q2 = ConstF(b, "q2", [Q], 1);
        b.Output("dq", b.Mul(b.Emit1("Clip", [b.Unary("Round", b.Binary("Div", yin, q2))], Attributes.From(("min", -8f), ("max", 7f))), q2));
        using var m = Kit.Compile(b.Build(), maxTokens: 64);
        var x = Kit.Rand(tokens * C, 93, 3f);
        x[0] = 0.125f;   // a tie: 0.5 → 0
        x[^1] = -0.375f;   // -1.5 → -2
        var y = Kit.Rand(tokens * C, 94, 3f);
        y[0] = 0.375f;   // 1.5 → 2
        Kit.Set(m, xin, x);
        Kit.Set(m, yin, y);
        var p = Kit.P(tokens);
        m.Run(p);
        float Code(float v) => Math.Min(Math.Max(MathF.Round(v / Q, MidpointRounding.ToEven), -8f), 7f);
        Assert.Equal(x.Select(Code).ToArray(), Kit.Out(m, "codes", p));
        Assert.Equal(y.Select(v => Code(v) * Q).ToArray(), Kit.Out(m, "dq", p));
        Assert.Equal(["FakeQuant", "FakeQuant+Dequant"], m.Segments.OfType<CpuCompiledSegment>().Single().Ops.OfType<FakeQuantOp>().Select(o => o.Name).Order().ToArray());
    }

    /// <summary>QuantizeLinear → DequantizeLinear of x as the ONNX importer writes them: <c>Mul(Clip(Round(Div(x, s)), -128, 127), s)</c>.</summary>
    private static Value Dequantized(GraphBuilder b, Value x, string suffix) => Requantize(b, x, S, "x" + suffix);

    /// <summary><c>Mul(Clip(Round(Div(v, q)), -128, 127), q)</c> with a one-element constant q.</summary>
    internal static Value Requantize(GraphBuilder b, Value v, float q, string suffix)
    {
        var scale = ConstF(b, "s" + suffix, [q], 1);
        var codes = b.Emit1("Clip", [b.Unary("Round", b.Binary("Div", v, scale))], Attributes.From(("min", -128f), ("max", 127f)));
        return b.Mul(codes, scale);
    }

    /// <summary>Weight rows [N, K] of int8 codes in [-127, 127] times a per-row scale (each row reaches ±127), as a folded DequantizeLinear.</summary>
    private static float[] QuantizedWeights(int seed)
    {
        var rng = new Random(seed);
        var values = new float[N * K];
        for (int r = 0; r < N; r++)
        {
            float scale = 0.001f * (1 + r % 7);
            for (int c = 0; c < K; c++)
            {
                int code = c == 0 ? (r % 2 == 0 ? 127 : -127) : rng.Next(-127, 128);
                values[r * K + c] = code * scale;
            }
        }

        return values;
    }
}
