using Sharplight.Graph;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Dynamically quantized products (#1714): the graph the ONNX importer writes for DynamicQuantizeLinear → MatMulInteger → scale Mul → bias
/// Add (Reduce max / min, Div, Round, Add, Clip, Sub, an f32 MatMul of integer weights) runs as one <see cref="DynamicInt8MatMulOp"/> with
/// integer dots enabled, and gives bit for bit the decomposed f32 graph's values (integer dots disabled; a fused activation to within
/// rounding): the codes are equal and the products exact integers. Covers a lone product with GELU, the merged q / k / v form (Slices, each with its scale and bias), DINOv2's
/// layer scale + residual, edge tiles in M and N and two K chunks.
/// </summary>
public class DynamicInt8MatMulTests
{
    private const int K = 576;   // two K chunks of the integer GEMM (512 + 64)
    private const int N = 40;    // an edge panel

    [Theory]
    [InlineData(1)]
    [InlineData(37)]
    [InlineData(200)]
    public void Matches_the_decomposed_graph(int tokens)
    {
        var tg = new TestGraph();
        var b = tg.B;
        Value[] inputs = [tg.InF("x1", TestGraph.T, K), tg.InF("x2", TestGraph.T, K), tg.InF("x3", TestGraph.T, K)];
        var rin = tg.InF("r", TestGraph.T, N);

        // A lone product: scale, bias, GELU.
        var (shifted, s) = Quantized(b, tg, inputs[0], "1");
        var w1 = tg.WF("w1", IntegerWeight(N * K, 71), N, K);
        var columnScale1 = b.Mul(s, tg.WF("ws1", Kit.Rand(N, 72, 0.01f), N));
        b.Output("gelu", b.Unary("Gelu", b.Add(tg.WF("b1", Kit.Rand(N, 73), N), b.Mul(b.MatMul(shifted, w1), columnScale1))));

        // Merged q / k / v: three Slices of one product, each with its own scale and (two of them) bias.
        (shifted, s) = Quantized(b, tg, inputs[1], "2");
        var w2 = tg.WF("w2", IntegerWeight(3 * N * K, 74), 3 * N, K);
        var merged = b.MatMul(shifted, w2);
        for (int i = 0; i < 3; i++)
        {
            var columnScale = b.Mul(s, tg.WF($"ws2_{i}", Kit.Rand(N, 75 + i, 0.01f), N));
            var part = b.Mul(b.Slice(merged, -1, i * N, N), columnScale);
            b.Output($"qkv{i}", i == 2 ? part : b.Add(tg.WF($"b2_{i}", Kit.Rand(N, 78 + i), N), part));
        }

        // DINOv2's output projection: scale, bias, layer scale, residual.
        (shifted, s) = Quantized(b, tg, inputs[2], "3");
        var w3 = tg.WF("w3", IntegerWeight(N * K, 81), N, K);
        var columnScale3 = b.Mul(s, tg.WF("ws3", Kit.Rand(N, 82, 0.01f), N));
        var biased = b.Add(b.Mul(b.MatMul(shifted, w3), columnScale3), tg.WF("b3", Kit.Rand(N, 83), N));
        b.Output("layer_scale", b.Add(b.Mul(biased, tg.WF("ls", Kit.Rand(N, 84, 0.1f), N)), rin));
        var graph = b.Build();

        var xs = inputs.Select((_, i) => Kit.Rand(tokens * K, 85 + i, 3f)).ToArray();
        xs[0][0] = 7.5f;   // an outlier, as DINOv2's activations have
        xs[2][^1] = -0.01f;   // a nearly all-positive tensor
        for (int i = 0; i < xs[2].Length - 1; i++)
        {
            xs[2][i] = Math.Abs(xs[2][i]);
        }

        var r = Kit.Rand(tokens * N, 86);
        var p = Kit.P(tokens);
        string[] outputs = ["gelu", "qkv0", "qkv1", "qkv2", "layer_scale"];
        (float[][] Values, int Fused) Run(bool intDot)
        {
            using var m = Kit.Compile(graph, maxTokens: 256, intDot: intDot);
            for (int i = 0; i < inputs.Length; i++)
            {
                Kit.Set(m, inputs[i], xs[i]);
            }

            Kit.Set(m, rin, r);
            m.Run(p);
            var segment = m.Segments.OfType<CpuCompiledSegment>().Single();
            return (outputs.Select(o => Kit.Out(m, o, p)).ToArray(), segment.Ops.OfType<DynamicInt8MatMulOp>().Count());
        }

        var (expected, unfused) = Run(intDot: false);
        var (actual, fused) = Run(intDot: true);
        Assert.Equal(0, unfused);
        Assert.Equal(IntGemm.Enabled && IntGemm.ExactProducts ? 3 : 0, fused);
        // The fused GELU runs over the stored tiles (the tail lanes of a tile row as a padded vector), the Gelu op over the whole tensor.
        Kit.AssertClose(expected[0], actual[0], 1e-6, 1e-6, outputs[0]);
        for (int i = 1; i < outputs.Length; i++)
        {
            Assert.True(expected[i].AsSpan().SequenceEqual(actual[i]), $"{outputs[i]} differs from the decomposed graph");
        }
    }

    /// <summary>A whole-tensor max and min of one tensor run as one <see cref="MinMaxOp"/>; a lone max as one too; values as the reduction's.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(4000)]
    public void Min_max_of_a_whole_tensor(int tokens)
    {
        const int C = 96;
        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, C);
        var yin = tg.InF("y", TestGraph.T, C);
        b.Output("max", Reduce(b, xin, "max"));
        b.Output("min", Reduce(b, xin, "min"));
        b.Output("ymax", Reduce(b, yin, "max"));
        using var m = Kit.Compile(b.Build(), maxTokens: 4096);
        var x = Kit.Rand(tokens * C, 91, 5f);
        var y = Kit.Rand(tokens * C, 92, 5f);
        x[tokens * C - 1] = -9f;
        y[tokens * C / 2] = 11f;
        Kit.Set(m, xin, x);
        Kit.Set(m, yin, y);
        var p = Kit.P(tokens);
        m.Run(p);
        Assert.Equal(x.Max(), Kit.Out(m, "max", p)[0]);
        Assert.Equal(-9f, Kit.Out(m, "min", p)[0]);
        Assert.Equal(11f, Kit.Out(m, "ymax", p)[0]);
        var ops = m.Segments.OfType<CpuCompiledSegment>().Single().Ops;
        Assert.Equal(["Reduce.MinMax", "Reduce.Max"], ops.OfType<MinMaxOp>().Select(o => o.Name).ToArray());
    }

    /// <summary>MatMulInteger's activation operand of DynamicQuantizeLinear(x) (codes - zero point) and the scale, reshaped as the importer does.</summary>
    private static (Value Shifted, Value Scale) Quantized(GraphBuilder b, TestGraph tg, Value x, string suffix)
    {
        var (codes, scale, zeroPoint) = DynamicQuantize(b, tg, x, suffix);
        return (b.Sub(codes, b.Reshape(zeroPoint, 1)), b.Reshape(scale, 1));
    }

    /// <summary>DynamicQuantizeLinear as the ONNX importer writes it (OnnxTranslator.DynamicQuantizeValues): codes, scale and zero point.</summary>
    private static (Value Codes, Value Scale, Value ZeroPoint) DynamicQuantize(GraphBuilder b, TestGraph tg, Value x, string suffix)
    {
        var hi = b.Emit1("Clip", [Reduce(b, x, "max")], Attributes.From(("min", 0f)));
        var lo = b.Emit1("Clip", [Reduce(b, x, "min")], Attributes.From(("max", 0f)));
        var range = b.Sub(hi, lo);
        range = b.Add(range, b.Binary("Equal", range, tg.WF("zero" + suffix, [0f], 1)));
        var scale = b.Binary("Div", range, tg.WF("qmax" + suffix, [255f], 1));
        var byteRange = Attributes.From(("min", 0f), ("max", 255f));
        var zeroPoint = b.Emit1("Clip", [b.Unary("Round", b.Binary("Div", b.Scale(lo, -1f), scale))], byteRange);
        var codes = b.Emit1("Clip", [b.Add(b.Unary("Round", b.Binary("Div", x, scale)), zeroPoint)], byteRange);
        return (codes, scale, zeroPoint);
    }

    private static Value Reduce(GraphBuilder b, Value x, string mode)
        => b.Emit1("Reduce", [x], Attributes.From(("mode", mode), ("axes", Enumerable.Range(0, x.Rank).Select(i => (long)i).ToArray()), ("keepdims", true)));

    /// <summary>Integer weights in [-128, 127] (int8 codes as the importer's f32 constant), the extremes included.</summary>
    private static float[] IntegerWeight(int n, int seed)
    {
        var rng = new Random(seed);
        var w = new float[n];
        for (int i = 0; i < n; i++)
        {
            w[i] = rng.Next(-128, 128);
        }

        w[0] = -128;
        w[1] = 127;
        return w;
    }
}
