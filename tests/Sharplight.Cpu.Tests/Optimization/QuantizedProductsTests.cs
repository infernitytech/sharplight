using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// Static int8 products (#1692): a product of fake-quantized activations (<c>Clip(Round(x / s)) · s</c>) and a weight of int8 codes times
/// one scale per row becomes the product of the codes with a Q8_0 weight of unit block scales, times one f32 vector.
/// </summary>
public class QuantizedProductsTests
{
    private const int K = 64;
    private const int N = 24;
    private const int Rows = 5;
    private const float ActivationScale = 0.0125f;

    /// <summary>Weight rows of int8 codes times a per-row scale (the largest code of each row is ±<paramref name="largest"/>).</summary>
    private static float[] QuantizedWeights(out float[] scales, int largest = 127)
    {
        var codes = Kit.Rand(N * K, 7, largest).Select(v => MathF.Round(v)).ToArray();
        scales = Enumerable.Range(0, N).Select(r => 0.001f * (r + 1)).ToArray();
        var values = new float[N * K];
        for (int r = 0; r < N; r++)
        {
            codes[r * K] = r % 2 == 0 ? largest : -largest;
            for (int c = 0; c < K; c++)
            {
                values[r * K + c] = codes[r * K + c] * scales[r];
            }
        }

        return values;
    }

    /// <summary>x [Rows, K] → QuantizeLinear / DequantizeLinear as the ONNX importer writes them → MatMul with <paramref name="weights"/> → + bias.</summary>
    private static ComputeGraph QdqProduct(float[] weights, float lo = -128, float hi = 127, bool weightAsConstant = false)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", Rows, K);
        var s = Scalar(b, ActivationScale);
        var codes = b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", x, s)])], Attributes.From(("min", lo), ("max", hi)));
        var dequantized = b.Mul(codes, s);
        var w = weightAsConstant ? ConstF(b, "w", weights, N, K) : tg.WF("w", weights, N, K);
        var y = b.Add(b.MatMul(dequantized, w), ConstF(b, "bias", Kit.Rand(N, 9, 0.5f), N));
        b.Output("y", y);
        return b.Build();
    }

    [Theory]
    [InlineData(false, 127)]
    [InlineData(true, 127)]
    [InlineData(false, 90)]
    public void FakeQuantizedProductBecomesAnInt8Product(bool weightAsConstant, int largest)
    {
        var g = QdqProduct(QuantizedWeights(out var scales, largest), weightAsConstant: weightAsConstant);

        var optimized = Optimize(g);

        var product = Assert.Single(optimized.Nodes, n => n.Op.Name == "MatMul");
        Assert.Equal(DataType.Q8_0, product.Inputs[1].Type);
        Assert.Equal("Clip", product.Inputs[0].Producer!.Op.Name);
        Assert.False(product.Attributes.Get(StandardOps.F32ActivationsAttribute, true));
        var scale = Assert.Single(optimized.Nodes, n => n.Op.Name == "Mul" && n.Inputs.Contains(product.Output));
        var factors = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(scale.Inputs[1].ConstantData).ToArray();
        for (int r = 0; r < N; r++)
        {
            Assert.Equal(ActivationScale * scales[r], factors[r], ActivationScale * scales[r] * 1e-6f);
        }

        // Codes times codes summed exactly, the scales applied once after: the float form's rounding only.
        AssertClose(g, optimized, RandomInputs(g), 1e-5);
    }

    [Fact]
    public void CodesAreTheWeightsOverTheirRowScale()
    {
        var weights = QuantizedWeights(out var scales);
        var optimized = Optimize(QdqProduct(weights));

        var w = Assert.Single(optimized.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Weight!;
        var decoded = Sharplight.Models.WeightValues.ReadFloats(w);
        for (int i = 0; i < decoded.Length; i++)
        {
            Assert.Equal(MathF.Round(weights[i] / scales[i / K]), decoded[i]);
        }
    }

    [Fact]
    public void RealValuedWeightsKeepTheFloatProduct()
    {
        var g = QdqProduct(Kit.Rand(N * K, 7, 0.1f));

        var optimized = Optimize(g);

        Assert.Equal(DataType.F32, Assert.Single(optimized.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
    }

    [Theory]
    [InlineData(0, 255)]
    [InlineData(-128, 255)]
    [InlineData(-128.5f, 127)]
    public void CodesOutsideInt8KeepTheFloatProduct(float lo, float hi)
    {
        var g = QdqProduct(QuantizedWeights(out _), lo, hi);

        var optimized = Optimize(g);

        Assert.Equal(DataType.F32, Assert.Single(optimized.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
    }

    [Fact]
    public void SwitchedOffKeepsTheFloatProduct()
    {
        var g = QdqProduct(QuantizedWeights(out _));

        var optimized = GraphOptimizer.Default.Without([GraphPasses.QuantizedProducts]).Optimize(g).Graph;

        Assert.Equal(DataType.F32, Assert.Single(optimized.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
    }

    /// <summary>Conv weights [o, c, k, k] of int8 codes times one scale per output channel.</summary>
    private static float[] QuantizedConvWeights(int o, int c, int k)
    {
        int row = c * k * k;
        var codes = Kit.Rand(o * row, 11, 127).Select(v => MathF.Round(v)).ToArray();
        var values = new float[codes.Length];
        for (int r = 0; r < o; r++)
        {
            codes[r * row] = 127;
            for (int i = 0; i < row; i++)
            {
                values[r * row + i] = codes[r * row + i] * 0.002f * (r + 1);
            }
        }

        return values;
    }

    /// <summary>
    /// x [batch, c, 8, 8] → QuantizeLinear / DequantizeLinear → Conv with int8-valued weights [16, c, k, k] (+ bias), optionally followed by
    /// the flatten to [batch, 16, patches] and the transpose to tokens of a vision transformer's patch embedding.
    /// </summary>
    private static ComputeGraph QdqConv(int c, int k, long[] strides, long[]? pads = null, bool bias = true, bool tokens = false, Dim? batch = null)
    {
        const int O = 16;
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", batch ?? 2, c, 8, 8);
        var s = Scalar(b, ActivationScale);
        var codes = b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", x, s)])], Attributes.From(("min", -128f), ("max", 127f)));
        List<Value> inputs = [b.Mul(codes, s), tg.WF("w", QuantizedConvWeights(O, c, k), O, c, k, k)];
        if (bias)
        {
            inputs.Add(ConstF(b, "bias", Kit.Rand(O, 9, 0.5f), O));
        }

        var y = b.Emit1("Conv", inputs, Attributes.From(("strides", strides), ("pads", pads ?? new long[4])));
        if (tokens)
        {
            y = b.Emit1("Permute", [b.Emit1("Reshape", [y], Attributes.From(("shape", new long[] { 0, O, -1 })))], Attributes.From(("perm", new[] { 0, 2, 1 })));
        }

        b.Output("y", y);
        return b.Build();
    }

    [Theory]
    [InlineData(3, 4, true)]
    [InlineData(4, 4, true)]
    [InlineData(4, 4, false)]
    [InlineData(3, 2, true)]
    public void PatchConvBecomesAnInt8Product(int c, int k, bool bias)
    {
        var g = QdqConv(c, k, [k, k], bias: bias);

        var optimized = Optimize(g);

        Assert.DoesNotContain(optimized.Nodes, n => n.Op.Name == "Conv");
        var product = Assert.Single(optimized.Nodes, n => n.Op.Name == "MatMul");
        Assert.Equal(DataType.Q8_0, product.Inputs[1].Type);
        long row = c * k * k;
        Assert.Equal((row + 63) / 64 * 64, product.Inputs[1].Shape[1].Fixed);
        Assert.Equal(row % 64 != 0, optimized.Nodes.Any(n => n.Op.Name == "Pad"));
        Assert.True(QuantizedProducts.IsInt8(product.Inputs[0]));
        AssertClose(g, optimized, RandomInputs(g), 1e-5);
    }

    [Fact]
    public void PatchEmbeddingTokensNeedNoTransposeBack()
    {
        var g = QdqConv(3, 4, [4, 4], tokens: true);

        var optimized = Optimize(g);

        // Only the permutation that gathers the patches is left: the one back to channels-first cancels the transpose to tokens (an
        // identity permutation may stay as the output's producer).
        Assert.Single(optimized.Nodes, n => n.Op.Name == "Permute" && !n.Attributes.Get<int[]>("perm").SequenceEqual([0, 1, 2]));
        Assert.DoesNotContain(optimized.Nodes, n => n.Op.Name == "Reshape" && n.Inputs[0].Producer?.Op.Name == "Add");
        AssertClose(g, optimized, RandomInputs(g), 1e-5);
    }

    [Fact]
    public void PatchConvKeepsASymbolicBatch()
    {
        var optimized = Optimize(QdqConv(3, 4, [4, 4], tokens: true, batch: TestGraph.T));

        Assert.Equal(DataType.Q8_0, Assert.Single(optimized.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
        Assert.Equal(TestGraph.T, optimized.Outputs["y"].Shape[0]);
    }

    [Theory]
    [InlineData(1, 1, 0)] // 1x1: two transposes per conv in a channels-first CNN
    [InlineData(4, 2, 0)] // overlapping windows
    [InlineData(4, 4, 1)] // padding
    [InlineData(3, 3, 0)] // a map the kernel does not tile (8 % 3)
    [InlineData(3, 1, 1)] // a CNN's 3x3 conv
    [InlineData(7, 2, 3)] // a ResNet stem
    public void OtherConvsBecomeConvsOfTheCodes(int k, int stride, int pad)
    {
        var g = QdqConv(3, k, [stride, stride], [pad, pad, pad, pad]);

        var optimized = Optimize(g);

        // #1709: the conv reads the integer codes (no dequantizing Mul in front of it), its weight is the codes times s · sₙ, and the
        // attribute tells the backends so.
        var conv = Assert.Single(optimized.Nodes, n => n.Op.Name == "Conv");
        Assert.DoesNotContain(optimized.Nodes, n => n.Op.Name == "MatMul");
        Assert.True(conv.Attributes.Get(StandardOps.Int8CodesAttribute, false));
        Assert.True(QuantizedProducts.IsInt8(conv.Inputs[0]));
        Assert.DoesNotContain(optimized.Nodes, n => n.Op.Name == "Mul");
        var (codes, scales) = QuantizedProducts.ConvCodes(conv.Inputs[1]) ?? throw new InvalidOperationException("no int8 rows");
        Assert.Equal(16 * 3 * k * k, codes.Length);
        for (int r = 0; r < scales.Length; r++)
        {
            Assert.Equal(ActivationScale * 0.002f * (r + 1), scales[r], ActivationScale * 0.002f * (r + 1) * 1e-5f);
        }

        AssertClose(g, optimized, RandomInputs(g), 1e-5);
    }

    /// <summary>x [2, 8, 9, 9] → QDQ → Pool (<paramref name="mode"/>, kernel <paramref name="k"/>, stride, pad) → QDQ of another scale.</summary>
    private static ComputeGraph QdqPool(string mode, int k, int stride, int pad)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 8, 9, 9);
        Value Qdq(Value v, float scale)
        {
            var s = Scalar(b, scale);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, s)])], Attributes.From(("min", -128f), ("max", 127f))), s);
        }

        var pooled = b.Emit1("Pool", [Qdq(x, ActivationScale)], Attributes.From(("kernel", new long[] { k, k }), ("strides", new long[] { stride, stride }),
            ("pads", new long[] { pad, pad, pad, pad }), ("mode", mode)));
        b.Output("y", Qdq(pooled, 0.0175f));
        return b.Build();
    }

    [Theory]
    [InlineData(3, 2, 1)] // a ResNet stem's max pool
    [InlineData(2, 2, 0)]
    public void MaxPoolOfFakeQuantizedActivationsPoolsTheCodes(int k, int stride, int pad)
    {
        var g = QdqPool("max", k, stride, pad);

        var optimized = Optimize(g);

        // #1735: the pool reads the codes and the scale comes after it, bit for bit the same values.
        var pool = Assert.Single(optimized.Nodes, n => n.Op.Name == "Pool");
        Assert.True(QuantizedProducts.IsInt8(pool.Inputs[0]));
        Assert.Contains(optimized.Nodes, n => n.Op.Name == "Mul" && n.Inputs.Contains(pool.Output));
        AssertClose(g, optimized, RandomInputs(g), 0);
    }

    [Theory]
    [InlineData("avg", 3, 2, 1)] // an average is not monotone in the codes' rounding
    [InlineData("max", 1, 2, 1)] // the first window covers only padding: its value would be the pool's lowest times the scale
    public void OtherPoolsKeepTheirDequantizedInput(string mode, int k, int stride, int pad)
    {
        var optimized = Optimize(QdqPool(mode, k, stride, pad));

        var pool = Assert.Single(optimized.Nodes, n => n.Op.Name == "Pool");
        Assert.Equal("Mul", pool.Inputs[0].Producer!.Op.Name);
    }

    [Fact]
    public void ConvOfRealValuedWeightsKeepsTheFloatForm()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 4, 8, 8);
        var s = Scalar(b, ActivationScale);
        var codes = b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", x, s)])], Attributes.From(("min", -128f), ("max", 127f)));
        var y = b.Emit1("Conv", [b.Mul(codes, s), tg.WF("w", Kit.Rand(16 * 4 * 9, 5, 0.3f), 16, 4, 3, 3)], Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
        b.Output("y", y);

        var optimized = Optimize(b.Build());

        var conv = Assert.Single(optimized.Nodes, n => n.Op.Name == "Conv");
        Assert.False(conv.Attributes.Get(StandardOps.Int8CodesAttribute, false));
        Assert.Single(optimized.Nodes, n => n.Op.Name == "Mul");
    }

    /// <summary>
    /// x [2, 4, 6, 6] → quantize (s₁, [lo₁, hi₁]) → dequantize (s₁) → optional ReLU → quantize (s₂, [lo₂, hi₂]) → dequantize (s₂), the
    /// output epilogue of every int8 conv of a QDQ CNN (#1903).
    /// </summary>
    private static ComputeGraph Requantize(bool relu, float s2, float lo1 = -128, float hi1 = 127, float lo2 = -128, float hi2 = 127)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 4, 6, 6);
        Value Quantize(Value v, float scale, float lo, float hi)
            => b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, Scalar(b, scale))])], Attributes.From(("min", lo), ("max", hi)));

        var dequantized = b.Mul(Quantize(x, ActivationScale, lo1, hi1), Scalar(b, ActivationScale));
        if (relu)
        {
            dequantized = b.Emit1("Relu", [dequantized]);
        }

        b.Output("y", b.Mul(Quantize(dequantized, s2, lo2, hi2), Scalar(b, s2)));
        return b.Build();
    }

    [Theory]
    [InlineData(true, -128, 127, -128, 127, 0, 127)] // QDQ → ReLU → QDQ: max(q, 0)
    [InlineData(false, -128, 127, -128, 127, -128, 127)] // Q(DQ(q)) = q
    [InlineData(true, -128, 127, 5, 100, 5, 100)]
    [InlineData(false, -100, 50, -128, 127, -100, 50)]
    public void RequantizeWithTheSameScaleIsOneClipOfTheCodes(bool relu, float lo1, float hi1, float lo2, float hi2, float lo, float hi)
    {
        var g = Requantize(relu, ActivationScale, lo1, hi1, lo2, hi2);

        var optimized = Optimize(g);

        // #1903: one quantize with the intersected bounds, bit for bit the same values (inputs saturate both ends of the codes).
        var clip = Assert.Single(optimized.Nodes, n => n.Op.Name == "Clip");
        Assert.Equal(lo, clip.Attributes.Get("min", float.NaN));
        Assert.Equal(hi, clip.Attributes.Get("max", float.NaN));
        Assert.Single(optimized.Nodes, n => n.Op.Name == "Round");
        Assert.DoesNotContain(optimized.Nodes, n => n.Op.Name == "Relu");
        AssertClose(g, optimized, RandomInputs(g, 2.5f), 0);
    }

    [Theory]
    [InlineData(true, 0.0175f, -128, 127)] // another scale
    [InlineData(true, 0.0125001f, -128, 127)] // a scale within PatternValues.Close is still another f32
    [InlineData(true, ActivationScale, -128, -1)] // the ReLU's interval does not meet [lo₂, hi₂]
    public void OtherRequantizationsKeepBothQuantizes(bool relu, float s2, float lo2, float hi2)
    {
        var g = Requantize(relu, s2, lo2: lo2, hi2: hi2);

        var optimized = Optimize(g);

        Assert.Equal(2, optimized.Nodes.Count(n => n.Op.Name == "Clip"));
        AssertClose(g, optimized, RandomInputs(g, 2.5f), 0);
    }

    /// <summary>
    /// x [2, 8, 9, 9] → quantize (s, [lo₁, hi₁]) → dequantize → 3x3 s2 max pool → optional ReLU → quantize (<paramref name="s2"/>,
    /// [lo₂, hi₂]) → dequantize; the pooled dequantized values are a second output (a residual's input). ResNet's stem (#1929).
    /// </summary>
    private static ComputeGraph PooledRequantize(bool relu, float s2, float lo1, float hi1, float lo2 = -128, float hi2 = 127)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 8, 9, 9);
        Value Quantize(Value v, float scale, float lo, float hi)
            => b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, Scalar(b, scale))])], Attributes.From(("min", lo), ("max", hi)));

        var dequantized = b.Mul(Quantize(x, ActivationScale, lo1, hi1), Scalar(b, ActivationScale));
        var pooled = b.Emit1("Pool", [dequantized], Attributes.From(("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }),
            ("pads", new long[] { 1, 1, 1, 1 }), ("mode", "max")));
        b.Output("residual", pooled);
        var requantized = relu ? b.Emit1("Relu", [pooled]) : pooled;
        b.Output("y", b.Mul(Quantize(requantized, s2, lo2, hi2), Scalar(b, s2)));
        return b.Build();
    }

    /// <summary>Runs <paramref name="body"/> with <c>SHARPLIGHT_QDQ_POOLED_CODES=1</c> (#1929; the default since #1931, whatever the process sets).</summary>
    private static void WithPooledCodes(Action body)
    {
        QuantizedProducts.PooledCodesOverride.Value = true;
        try
        {
            body();
        }
        finally
        {
            QuantizedProducts.PooledCodesOverride.Value = null;
        }
    }

    [Fact]
    public void PooledRequantizeIsKeptWhenOff()
    {
        // SHARPLIGHT_QDQ_POOLED_CODES=0 (#1929 on by default since #1931): the post-pool QDQ stays.
        QuantizedProducts.PooledCodesOverride.Value = false;
        try
        {
            var optimized = Optimize(PooledRequantize(false, ActivationScale, 0, 127));

            Assert.Equal(2, optimized.Nodes.Count(n => n.Op.Name == "Clip"));
            Assert.False(QuantizedProducts.IsInt8(Assert.Single(optimized.Nodes, n => n.Op.Name == "Pool").Output));
        }
        finally
        {
            QuantizedProducts.PooledCodesOverride.Value = null;
        }
    }

    [Fact]
    public void PooledRequantizeDropsByDefault()
    {
        // #1931: on by default, the GPUs fold the pool whose codes int8 convolutions read directly.
        var optimized = Optimize(PooledRequantize(false, ActivationScale, 0, 127));

        Assert.Single(optimized.Nodes, n => n.Op.Name == "Clip");
        Assert.True(QuantizedProducts.IsInt8(Assert.Single(optimized.Nodes, n => n.Op.Name == "Pool").Output));
    }

    [Theory]
    [InlineData(false, 0, 127)] // ResNet's stem: codes of a ReLU'd conv
    [InlineData(false, -128, 127)]
    [InlineData(true, 0, 127)] // the ReLU keeps every code
    public void RequantizeOfPooledCodesIsThePooledCodes(bool relu, float lo1, float hi1)
    {
        var g = PooledRequantize(relu, ActivationScale, lo1, hi1);
        ComputeGraph optimized = null!;

        WithPooledCodes(() => optimized = Optimize(g));

        // #1929: the pool reads the codes (#1735), and its output is the codes of the second quantize too: one quantize, no ReLU.
        var pool = Assert.Single(optimized.Nodes, n => n.Op.Name == "Pool");
        WithPooledCodes(() => Assert.True(QuantizedProducts.IsInt8(pool.Output)));
        Assert.Single(optimized.Nodes, n => n.Op.Name == "Clip");
        Assert.Single(optimized.Nodes, n => n.Op.Name == "Round");
        Assert.DoesNotContain(optimized.Nodes, n => n.Op.Name == "Relu");
        Assert.All(optimized.Nodes.Where(n => n.Op.Name == "Mul"), n => Assert.Contains(pool.Output, n.Inputs));
        AssertClose(g, optimized, RandomInputs(g, 2.5f), 0);
    }

    [Theory]
    [InlineData(false, 0.0175f, 0, 127, -128, 127)] // another scale
    [InlineData(false, ActivationScale, 0, 127, 5, 100)] // the second clip cuts codes
    [InlineData(true, ActivationScale, -128, 127, -128, 127)] // the ReLU cuts the negative codes
    public void OtherRequantizationsOfPooledCodesKeepBothQuantizes(bool relu, float s2, float lo1, float hi1, float lo2, float hi2)
    {
        var g = PooledRequantize(relu, s2, lo1, hi1, lo2, hi2);
        ComputeGraph optimized = null!;

        WithPooledCodes(() => optimized = Optimize(g));

        Assert.Equal(2, optimized.Nodes.Count(n => n.Op.Name == "Clip"));
        AssertClose(g, optimized, RandomInputs(g, 2.5f), 0);
    }

    [Fact]
    public void PoolsWithoutTapsAreNoCodes()
    {
        // A window that covers only padding has the pool's lowest value, not a code (OtherPoolsKeepTheirDequantizedInput's 1x1 s2 pad 1 pool).
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 8, 9, 9);
        var codes = b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", x, Scalar(b, ActivationScale))])], Attributes.From(("min", -128f), ("max", 127f)));
        var pooled = b.Emit1("Pool", [codes], Attributes.From(("kernel", new long[] { 1, 1 }), ("strides", new long[] { 2, 2 }),
            ("pads", new long[] { 1, 1, 1, 1 }), ("mode", "max")));
        var covering = b.Emit1("Pool", [codes], Attributes.From(("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }),
            ("pads", new long[] { 1, 1, 1, 1 }), ("mode", "max")));
        var average = b.Emit1("Pool", [codes], Attributes.From(("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }),
            ("pads", new long[] { 1, 1, 1, 1 }), ("mode", "avg")));

        WithPooledCodes(() =>
        {
            Assert.False(QuantizedProducts.IsInt8(pooled));
            Assert.True(QuantizedProducts.IsInt8(covering));
            Assert.False(QuantizedProducts.IsInt8(average));
        });
    }
}
