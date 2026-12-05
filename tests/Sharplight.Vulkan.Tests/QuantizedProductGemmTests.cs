using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Static int8 QDQ products (#1692) on the GPU: <see cref="GraphOptimizer"/> turns <c>MatMul(Clip(Round(x / s)) · s, W)</c> with int8-valued weight
/// rows into a product of the codes with a Q8_0 weight of unit block scales; the int8 GEMMs take it at prompt sizes (also Vulkan's
/// <c>gemm_mmq</c>, which Q8_0 otherwise takes only for large products), its q8_1 rows are the codes themselves (<c>x→int8 q8</c>), and on
/// CUDA the hand-written int8 MMA GEMM applies the group after the product in its store (scales, output quantize / dequantize, bias,
/// GELU, residual). Every case matches the CPU oracle.
/// </summary>
public sealed class QuantizedProductGemmTests
{
    private const int K = 256;
    private const int N = 384;
    private const float InputScale = 0.02f;
    private const float OutputScale = 0.05f;

    /// <summary>x [T, K] → QDQ → MatMul (int8 codes × row scales) → [QDQ] → + bias → GELU or + residual, as an ONNX QDQ file imports.</summary>
    private static (ComputeGraph Graph, Value X, Value? Residual) QdqLayer(bool outputQdq, bool residual)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, K);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s)
        {
            var scale = Constant($"q{s:R}", [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        var codes = Rnd.F((long)N * K, 1692, 127f);
        var weights = new float[codes.Length];
        for (int r = 0; r < N; r++)
        {
            float scale = 0.0005f * (1 + r % 7);
            codes[r * K] = 127;
            for (int c = 0; c < K; c++)
            {
                weights[r * K + c] = MathF.Round(codes[r * K + c]) * scale;
            }
        }

        var y = b.MatMul(Qdq(x, InputScale), tg.WF("w", weights, N, K));
        if (outputQdq)
        {
            y = Qdq(y, OutputScale);
        }

        y = b.Add(y, Constant("bias", Rnd.F(N, 7, 0.5f), N));
        Value? r0 = null;
        if (residual)
        {
            r0 = tg.InF("r", TG.T, N);
            y = b.Add(y, r0);
        }
        else
        {
            y = b.Emit1("Gelu", [y]);
        }

        b.Output("y", y);
        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x, r0);
    }

    [Theory]
    [InlineData(false, false, 200)]
    [InlineData(true, false, 200)]
    [InlineData(true, true, 200)]
    [InlineData(true, true, 40)]
    public void QdqProductRunsAsAnInt8Gemm(bool outputQdq, bool residual, int t)
    {
        Gpu.Require();
        var (g, x, r) = QdqLayer(outputQdq, residual);
        Assert.Equal(DataType.Q8_0, Assert.Single(g.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
        var labels = new List<string>();
        var inputs = new List<(Value V, Array Data)> { (x, Rnd.F((long)t * K, 3, 2f)) };
        if (r is not null)
        {
            inputs.Add((r, Rnd.F((long)t * N, 4, 1f)));
        }

        // A requantized output may move by one step of its scale where the product lands on a rounding tie (f32 rounding of the scales).
        double atol = outputQdq ? OutputScale * 1.01 : 1e-4;
        Diff.Check("MatMul.qdq-int8", g, [new Step(t, 0, [.. inputs])], atol: atol, rtol: 1e-4, maxTokens: 256, what: $"T={t} output QDQ {outputQdq} residual {residual}",
            inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        bool int8Matrices = Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixInt8) || Gpu.Device.Info.Features.Contains(DeviceFeatures.NativeGemmInt8);
        Assert.SkipUnless(int8Matrices, "The device has no int8 matrix products.");
        Assert.Contains(labels, l => l.Contains("x→int8 q8", StringComparison.Ordinal));
        Assert.Contains(labels, l => l.Contains("mmq", StringComparison.Ordinal));
        if (Gpu.Device.Info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred))
        {
            Assert.Contains(labels, l => l.Contains("native mmq", StringComparison.Ordinal) && l.Contains(residual ? "Add,Add]" : "Gelu]", StringComparison.Ordinal));
        }
    }

    /// <summary>
    /// x [T, 3, size, size] → QDQ → patch Conv (kernel = stride = <paramref name="patch"/>, int8 codes × channel scales, bias) → flatten → transpose
    /// to tokens [T, patches, 96], a vision transformer's patch embedding as a QDQ file imports (#1703).
    /// </summary>
    private static (ComputeGraph Graph, Value X) QdqPatchEmbedding(int patch, int size)
    {
        const int C = 3;
        const int O = 96;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, C, size, size);
        int row = C * patch * patch;
        var codes = Rnd.F((long)O * row, 1703, 127f);
        var weights = new float[codes.Length];
        for (int r = 0; r < O; r++)
        {
            codes[r * row] = -127;
            for (int c = 0; c < row; c++)
            {
                weights[r * row + c] = MathF.Round(codes[r * row + c]) * 0.0004f * (1 + r % 5);
            }
        }

        var scale = b.Constant("s", DataType.F32, new Shape(1), BitConverter.GetBytes(InputScale));
        var dequantized = b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", x, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        var bias = b.Constant("bias", DataType.F32, new Shape(O), System.Runtime.InteropServices.MemoryMarshal.AsBytes(Rnd.F(O, 8, 0.5f).AsSpan()).ToArray());
        var y = b.Emit1("Conv", [dequantized, tg.WF("w", weights, O, C, patch, patch), bias], Attributes.From(("strides", new long[] { patch, patch })));
        y = b.Emit1("Permute", [b.Emit1("Reshape", [y], Attributes.From(("shape", new long[] { 0, O, -1 })))], Attributes.From(("perm", new[] { 0, 2, 1 })));
        b.Output("y", y);
        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }

    [Theory]
    [InlineData(8, 64, 12)] // K = 192 (a multiple of 64: no padding)
    [InlineData(14, 56, 16)] // K = 588 → 640 (DINOv2's patch)
    public void QdqPatchConvRunsAsAnInt8Gemm(int patch, int size, int t)
    {
        Gpu.Require();
        var (g, x) = QdqPatchEmbedding(patch, size);
        Assert.DoesNotContain(g.Nodes, n => n.Op.Name == "Conv");
        Assert.Equal(DataType.Q8_0, Assert.Single(g.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
        var labels = new List<string>();
        Diff.Check("Conv.qdq-patch-int8", g, [new Step(t, 0, [(x, Rnd.F((long)t * 3 * size * size, 5, 2f))])], atol: 1e-4, rtol: 1e-4, maxTokens: 32,
            what: $"patch {patch} T={t}", inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        bool int8Matrices = Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixInt8) || Gpu.Device.Info.Features.Contains(DeviceFeatures.NativeGemmInt8);
        Assert.SkipUnless(int8Matrices, "The device has no int8 matrix products.");
        Assert.Contains(labels, l => l.Contains("x→int8 q8", StringComparison.Ordinal));
        Assert.Contains(labels, l => l.Contains("mmq", StringComparison.Ordinal));
    }
}
