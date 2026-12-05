using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// Static int8 products of weights that are int8 codes times row scales (<see cref="ScaledCodesWeightSource"/>, #1743: what the ONNX
/// importer makes of a weight's <c>DequantizeLinear</c>): the pass takes the codes instead of recovering them from the f32 values, with the
/// same result to the bit.
/// </summary>
public class QuantizedProductsCodedWeightTests
{
    private const int K = 64;
    private const int Rows = 5;
    private const float ActivationScale = 0.0125f;

    /// <summary>
    /// Codes [n, K] with ±127 in most rows; row 1 holds only 0 and -128 (its codes become -127 with a scale of 128 / 127 times the source's),
    /// row 2 only zeros, row 3 a largest code of 90.
    /// </summary>
    private static (sbyte[] Codes, float[] Scales) Codes(int n, int seed)
    {
        var codes = Kit.Rand(n * K, seed, 127).Select(v => (sbyte)MathF.Round(v)).ToArray();
        var scales = Enumerable.Range(0, n).Select(r => 0.0013f * (r + 1)).ToArray();
        for (int r = 0; r < n; r++)
        {
            var row = codes.AsSpan(r * K, K);
            switch (r)
            {
                case 1:
                    for (int i = 0; i < K; i++)
                    {
                        row[i] = (sbyte)(i % 3 == 0 ? -128 : 0);
                    }

                    break;
                case 2:
                    row.Clear();
                    break;
                case 3:
                    for (int i = 0; i < K; i++)
                    {
                        row[i] = (sbyte)Math.Clamp((int)row[i], -89, 89);
                    }

                    row[5] = 90;
                    break;
                default:
                    row[0] = (sbyte)(r % 2 == 0 ? 127 : -127);
                    break;
            }
        }

        return (codes, scales);
    }

    /// <summary>The values of the codes as the importer's dequantization computes them: (float)(code · (double)scale).</summary>
    private static float[] Values(sbyte[] codes, float[] scales, int k)
        => [.. codes.Select((c, i) => (float)(c * (double)scales[i / k]))];

    private static Value Weight(TestGraph tg, string name, sbyte[] codes, float[] scales, bool coded, params long[] dims)
    {
        if (!coded)
        {
            return tg.WF(name, Values(codes, scales, codes.Length / scales.Length), dims);
        }

        tg.Weights[name] = new WeightInfo
        {
            Name = name, Type = DataType.F32, Shape = new Shape(dims.Select(d => (Dim)d)),
            Source = new ScaledCodesWeightSource(scales.Length, codes.Length / scales.Length, () => codes, scales),
        };
        return tg.B.Weight(name);
    }

    private static Value FakeQuantized(TestGraph tg, params Dim[] dims)
    {
        var b = tg.B;
        var s = Scalar(b, ActivationScale);
        var codes = b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", tg.InF("x", dims), s)])], Attributes.From(("min", -128f), ("max", 127f)));
        return b.Mul(codes, s);
    }

    /// <summary>x → fake quantization → one product with an [n, K] weight per entry of <paramref name="widths"/> (siblings merge into one).</summary>
    private static ComputeGraph Products(bool coded, params int[] widths)
    {
        var tg = new TestGraph();
        var x = FakeQuantized(tg, Rows, K);
        for (int i = 0; i < widths.Length; i++)
        {
            var (codes, scales) = Codes(widths[i], 7 + i);
            tg.B.Output($"y{i}", tg.B.MatMul(x, Weight(tg, $"w{i}", codes, scales, coded, widths[i], K)));
        }

        return tg.B.Build();
    }

    /// <summary>The Q8_0 weights and the scale vectors of the optimized products, as bytes.</summary>
    private static List<byte[]> ProductData(ComputeGraph optimized)
    {
        var data = new List<byte[]>();
        foreach (var product in optimized.Nodes.Where(n => n.Op.Name == "MatMul"))
        {
            Assert.Equal(DataType.Q8_0, product.Inputs[1].Type);
            using (var pooled = product.Inputs[1].Weight!.ReadPooled())
            {
                data.Add(pooled.Span.ToArray());
            }

            var scale = Assert.Single(optimized.Nodes, n => n.Op.Name == "Mul" && n.Inputs.Contains(product.Output));
            data.Add(scale.Inputs[1].ConstantData!.ToArray());
        }

        return data;
    }

    [Theory]
    [InlineData(new[] { 24 })]
    [InlineData(new[] { 24, 8, 8 })] // merged projections: the rows of all weights, still coded
    public void CodedWeightsGiveTheProductsOfTheirValues(int[] widths)
    {
        var g = Products(true, widths);
        var fromValues = Optimize(Products(false, widths));
        var fromCodes = Optimize(g);

        var expected = ProductData(fromValues);
        var actual = ProductData(fromCodes);
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i], actual[i]);
        }

        AssertClose(g, fromCodes, RandomInputs(g), 1e-5);
    }

    [Fact]
    public void MergedCodedWeightsStayCoded()
    {
        var tg = new TestGraph();
        var parts = new List<WeightInfo>();
        foreach (int n in new[] { 4, 6 })
        {
            var (codes, scales) = Codes(n, n);
            Weight(tg, $"w{n}", codes, scales, true, n, K);
            parts.Add(tg.Weights[$"w{n}"]);
        }

        var merged = WeightInfo.ConcatRows("w4+w6", parts);

        var source = Assert.IsType<ScaledCodesWeightSource>(merged.Source);
        Assert.Equal(10, source.Rows);
        var values = WeightValues.ReadFloats(merged);
        Assert.Equal([.. WeightValues.ReadFloats(parts[0]), .. WeightValues.ReadFloats(parts[1])], values);
    }

    [Theory]
    [InlineData(4, 4, 0)] // a patch convolution (int8 product)
    [InlineData(3, 1, 1)] // a 3x3 convolution of the codes (#1709)
    public void CodedConvWeightsGiveTheConvsOfTheirValues(int k, int stride, int pad)
    {
        const int O = 6;
        ComputeGraph Conv(bool coded)
        {
            var tg = new TestGraph();
            var (codes, scales) = Codes(O, 3, 3 * k * k);
            var w = Weight(tg, "w", codes, scales, coded, O, 3, k, k);
            tg.B.Output("y", tg.B.Emit1("Conv", [FakeQuantized(tg, 2, 3, 8, 8), w], Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }))));
            return tg.B.Build();
        }

        var g = Conv(true);
        var fromValues = Optimize(Conv(false));
        var fromCodes = Optimize(g);

        if (fromCodes.Nodes.SingleOrDefault(n => n.Op.Name == "Conv") is { } conv)
        {
            Assert.True(conv.Attributes.Get(StandardOps.Int8CodesAttribute, false));
            var expected = QuantizedProducts.ConvCodes(Assert.Single(fromValues.Nodes, n => n.Op.Name == "Conv").Inputs[1])!.Value;
            var actual = QuantizedProducts.ConvCodes(conv.Inputs[1])!.Value;
            Assert.Equal(expected.Codes, actual.Codes);
            Assert.Equal(expected.Scales, actual.Scales);
            Assert.Equal(Read(Assert.Single(fromValues.Nodes, n => n.Op.Name == "Conv").Inputs[1].Weight!), Read(conv.Inputs[1].Weight!));
        }
        else
        {
            Assert.NotEmpty(ProductData(fromCodes));
            Assert.Equal(ProductData(fromValues), ProductData(fromCodes));
        }

        AssertClose(g, fromCodes, RandomInputs(g), 1e-5);
    }

    /// <summary><see cref="Codes(int, int)"/> with rows of <paramref name="k"/> codes inside [-127, 127] (a row of -128 and odd codes has no int8 scale).</summary>
    private static (sbyte[] Codes, float[] Scales) Codes(int n, int seed, int k)
    {
        var (codes, scales) = Codes(Math.Max(n, n * k / K + 1), seed);
        return ([.. codes.AsSpan(0, n * k).ToArray().Select(c => Math.Max(c, (sbyte)-127))], scales.AsSpan(0, n).ToArray());
    }

    private static byte[] Read(WeightInfo w)
    {
        using var pooled = w.ReadPooled();
        return pooled.Span.ToArray();
    }

    [Fact]
    public void ValuesAreTheCodesTimesTheirRowScale()
    {
        var (codes, scales) = Codes(8, 3);
        var source = new ScaledCodesWeightSource(8, K, () => codes, scales);

        var bytes = new byte[source.ByteLength];
        source.Read(0, bytes);

        Assert.Equal(Values(codes, scales, K), MemoryMarshal.Cast<byte, float>(bytes).ToArray());
    }
}
