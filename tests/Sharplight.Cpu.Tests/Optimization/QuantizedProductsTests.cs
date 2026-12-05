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
}
