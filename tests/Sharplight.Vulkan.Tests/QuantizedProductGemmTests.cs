using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Static int8 QDQ products (#1692) on the GPU: <see cref="GraphOptimizer"/> turns <c>MatMul(Clip(Round(x / s)) · s, W)</c> with int8-valued weight
/// rows into a product of the codes with a Q8_0 weight of unit block scales; the int8 GEMMs take it at prompt sizes (also Vulkan's
/// <c>gemm_mmq</c>, which Q8_0 otherwise takes only for large products), its q8_1 rows are the codes themselves (<c>x→int8 q8</c>), and on
/// CUDA the hand-written int8 MMA GEMM applies the group after the product in its store (scales, output quantize / dequantize, bias,
/// GELU, residual). Every case matches the CPU oracle. #1702: the kernel making the codes (with a LayerNorm before them, in its row
/// kernel) writes their q8_1 rows in the integer form for the int8 GEMM steps, so those launch no quantization of their own. #1715: an
/// encoder attention's output codes come from <c>fe</c>'s epilogue (<c>O_Q8</c>), so no Div·Round·Clip launch runs at those steps.
/// #1704: on Vulkan the Slang int8 GEMM sums such products in int32 over all of K and applies the group in its store too.
/// </summary>
public sealed class QuantizedProductGemmTests
{
    private const int K = 256;
    private const int N = 384;
    private const float InputScale = 0.02f;
    private const float OutputScale = 0.05f;

    /// <summary>
    /// x [T, K] → [LayerNorm] → QDQ → MatMul (int8 codes × row scales) → [QDQ] → + bias → GELU or ([· layer-scale gamma] + residual), as an
    /// ONNX QDQ file imports (DINOv2's layer scale: four tensors after the product, #1710).
    /// </summary>
    private static (ComputeGraph Graph, Value X, Value? Residual) QdqLayer(bool outputQdq, bool residual, bool layerNorm = false, bool layerScale = false,
        int k = K)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, k);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s)
        {
            var scale = Constant($"q{s:R}", [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        var codes = Rnd.F((long)N * k, 1692, 127f);
        var weights = new float[codes.Length];
        for (int r = 0; r < N; r++)
        {
            float scale = 0.0005f * (1 + r % 7);
            codes[r * k] = 127;
            for (int c = 0; c < k; c++)
            {
                weights[r * k + c] = MathF.Round(codes[r * k + c]) * scale;
            }
        }

        var input = layerNorm ? b.Emit1("LayerNorm", [x, Constant("lnw", Rnd.F(k, 11, 1f), k), Constant("lnb", Rnd.F(k, 12, 0.2f), k)], Attributes.From(("eps", 1e-6f))) : x;
        var y = b.MatMul(Qdq(input, layerNorm ? 0.03f : InputScale), tg.WF("w", weights, N, k));
        if (outputQdq)
        {
            y = Qdq(y, OutputScale);
        }

        y = b.Add(y, Constant("bias", Rnd.F(N, 7, 0.5f), N));
        Value? r0 = null;
        if (residual)
        {
            r0 = tg.InF("r", TG.T, N);
            if (layerScale)
            {
                y = b.Mul(y, Constant("gamma", Rnd.F(N, 8, 0.3f), N));
            }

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
    [InlineData(false, false, 200, false)]
    [InlineData(true, false, 200, false)]
    [InlineData(true, true, 200, false)]
    [InlineData(true, true, 40, false)]
    [InlineData(true, true, 200, true)]
    [InlineData(true, false, 40, true)]
    [InlineData(true, true, 20, true)]
    [InlineData(false, true, 4, true)]
    [InlineData(true, true, 200, false, true)]
    [InlineData(true, true, 20, false, true)]
    [InlineData(true, true, 2, false, true)]
    [InlineData(true, true, 40, false, true, 2048)] // few rows, long K: split K (#1746: the reduction applies the group)
    [InlineData(true, false, 40, false, false, 2048)]
    public void QdqProductRunsAsAnInt8Gemm(bool outputQdq, bool residual, int t, bool layerNorm, bool layerScale = false, int k = K)
    {
        Gpu.Require();
        var (g, x, r) = QdqLayer(outputQdq, residual, layerNorm, layerScale, k);
        Assert.Equal(DataType.Q8_0, Assert.Single(g.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
        var labels = new List<string>();
        var inputs = new List<(Value V, Array Data)> { (x, Rnd.F((long)t * k, 3, 2f)) };
        if (r is not null)
        {
            inputs.Add((r, Rnd.F((long)t * N, 4, 1f)));
        }

        // A requantized output may move by one step of its scale where the product lands on a rounding tie (f32 rounding of the scales).
        double atol = outputQdq ? OutputScale * 1.01 : 1e-4;
        Diff.Check("MatMul.qdq-int8", g, [new Step(t, 0, [.. inputs])], atol: atol, rtol: 1e-4, maxTokens: 256,
            what: $"T={t} K={k} output QDQ {outputQdq} residual {residual} LayerNorm {layerNorm} layer scale {layerScale}",
            inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        bool int8Matrices = Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixInt8) || Gpu.Device.Info.Features.Contains(DeviceFeatures.NativeGemmInt8);
        Assert.SkipUnless(int8Matrices, "The device has no int8 matrix products.");
        // The quantization launch remains for the steps below the int8 GEMMs (the row kernel writes the rows from there, #1702).
        Assert.Contains(labels, l => l.Contains("x→int8 q8", StringComparison.Ordinal));
        Assert.Contains(labels, l => l.Contains("mmq", StringComparison.Ordinal));
        if (layerNorm && Sharplight.Shaders.DiagnosticSwitches.LayerNormHead)
        {
            Assert.Contains(labels, l => l.Contains("LayerNorm+fused[Div,Round,Clip]", StringComparison.Ordinal));
            Assert.DoesNotContain(labels, l => l.StartsWith("layernorm ", StringComparison.Ordinal));
        }
        if (Gpu.Device.Info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred))
        {
            Assert.Contains(labels, l => l.Contains("native mmq", StringComparison.Ordinal) && l.Contains(residual ? layerScale ? "Add,Mul,Add]" : "Add,Add]" : "Gelu]", StringComparison.Ordinal));
        }
        else if (Gpu.Device.Info.Features.Contains(DeviceFeatures.NativeGemmInt8) && !layerScale)
        {
            // CUDA Blackwell (#1826): the hand-written int8 MMA GEMM serves the integer product without being preferred and applies the group
            // (up to three tensors) in its store (#1692); the layer-scale group (four tensors) stays its own launch there.
            Assert.Contains(labels, l => l.Contains("native mmq", StringComparison.Ordinal) && l.Contains(residual ? "Add,Add]" : "Gelu]", StringComparison.Ordinal));
        }
        else if (Gpu.Device.Info.Features.Contains(DeviceFeatures.MatrixInt8) && Gpu.Device.Info.Provider != CudaProvider.ProviderName && t >= 33)
        {
            // #1704: the Slang int8 GEMM's integer form applies the group in its store — SPIR-V compiles only (MmqEpilogueWeights), so not
            // on CUDA devices without the native int8 GEMM (#1826). #1746: also the layer-scale group (four tensors), and in the split-K
            // reduction where the launch splits K.
            string tail = residual ? layerScale ? "Add,Mul,Add]" : "Add,Add]" : "Gelu]";
            Assert.Contains(labels, l => (l.Contains("mmq fused[", StringComparison.Ordinal) || l.Contains("mmq split-k reduce fused[", StringComparison.Ordinal))
                                         && l.Contains(tail, StringComparison.Ordinal));
            if (k > K && Sharplight.Shaders.DiagnosticSwitches.MmqReduceEpilogue)
            {
                Assert.Contains(labels, l => l.Contains("mmq split-k reduce fused[", StringComparison.Ordinal) && l.Contains(tail, StringComparison.Ordinal));
            }
        }
    }

    /// <summary>
    /// A QDQ encoder's MLP (#1747, ViT-B/16's widths): x [T, 768] → QDQ → int8 up projection + bias → GELU → f32-weights down projection [3072 → 768] (the projection
    /// static int8 QDQ files leave unquantized) + residual. On Vulkan devices with the mma accumulator layout the int8 GEMM's store writes
    /// the GELU output as the block-split rows (block-scaled under fast precision) the down projection's split-f16 GEMM reads
    /// (<c>Y_SPLIT</c>, label "→block-split"), so no <c>split_rows</c> launch converts its f32 rows; at 4 rows (matvec) and 40 (below the store's
    /// split rows) the f32 rows are converted as before. Matches the CPU oracle at every step (fast precision: single f16 products, so a
    /// tolerance relative to the output's RMS, as with the store off).
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Strict, false)]
    [InlineData(MatrixPrecision.Fast, false)]
    [InlineData(MatrixPrecision.Fast, true)]
    public void QdqMlpDownProjectionReadsTheInt8GemmsSplitRows(MatrixPrecision precision, bool elementwiseReader)
    {
        Gpu.Require();
        const int Width = 768, Hidden = 3072;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, Width);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        var scale = Constant("sx", [InputScale], 1);
        var codes = b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", x, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        var w = Rnd.F((long)Hidden * Width, 1747, 127f);
        for (int r = 0; r < Hidden; r++)
        {
            float s = 0.0005f * (1 + r % 7);
            w[r * Width] = 127;
            for (int c = 0; c < Width; c++)
            {
                w[r * Width + c] = MathF.Round(w[r * Width + c]) * s;
            }
        }

        var h = b.Emit1("Gelu", [b.Add(b.MatMul(codes, tg.WF("w1", w, Hidden, Width)), Constant("b1", Rnd.F(Hidden, 7, 0.5f), Hidden))]);
        var y = b.Add(b.Add(b.MatMul(h, tg.WF("w2", Rnd.F((long)Width * Hidden, 8, 0.02f), Width, Hidden)), Constant("b2", Rnd.F(Width, 9, 0.5f), Width)), x);
        b.Output("y", y);
        if (elementwiseReader)
        {
            // An elementwise op reads the GELU output too: the store keeps writing its f32 rows next to the split rows (Y_SPLIT 1).
            b.Output("s", b.Mul(h, h));
        }

        var g = GraphOptimizer.Default.Optimize(b.Build()).Graph;
        var labels = new List<string>();
        Step Rows(int t) => new(t, 0, [(x, Rnd.F((long)t * Width, 3 + t, 2f))]);
        Diff.Check("MatMul.qdq-mlp", g, [Rows(4), Rows(40), Rows(600)], atol: 2e-3, rtol: 2e-3, maxTokens: 600, precision: precision,
            rmsTol: precision == MatrixPrecision.Fast ? 5e-3 : 0,
            what: $"QDQ MLP {precision} elementwise reader {elementwiseReader}", inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        var features = Gpu.Device!.Info.Features;
        Assert.SkipUnless(features.Contains(DeviceFeatures.MatrixInt8) && features.Contains(DeviceFeatures.MatrixMmaLayout)
            && Gpu.Device.Info.Provider != CudaProvider.ProviderName, "The int8 GEMM's split-row store needs Vulkan with int8 matrices and the mma layout.");
        Assert.True(labels.Any(l => l.Contains("mmq fused[", StringComparison.Ordinal) && l.Contains("Gelu] →block-split", StringComparison.Ordinal))
            && !labels.Any(l => l.Contains("split_rows", StringComparison.Ordinal)), string.Join(" | ", labels));
    }

    /// <summary>
    /// x [T, K] → QDQ → q / k / v products (int8 codes × row scales, one x) → output QDQ (each its own scale) → + bias, as an ONNX QDQ
    /// encoder's attention projections import (#1710): the optimizer merges them into one product over the concatenated rows.
    /// </summary>
    private static (ComputeGraph Graph, Value X) QdqProjections(int members, int k = K)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, k);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s, string name)
        {
            var scale = Constant(name, [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        var codes = Qdq(x, InputScale, "sx");
        for (int m = 0; m < members; m++)
        {
            var w = Rnd.F((long)N * k, 1710 + m, 127f);
            for (int r = 0; r < N; r++)
            {
                float scale = 0.0005f * (1 + (r + m) % 7);
                w[r * k] = 127;
                for (int c = 0; c < k; c++)
                {
                    w[r * k + c] = MathF.Round(w[r * k + c]) * scale;
                }
            }

            var y = Qdq(b.MatMul(codes, tg.WF($"w{m}", w, N, k)), OutputScale * (1 + 0.3f * m), $"so{m}");
            b.Output($"y{m}", b.Add(y, Constant($"bias{m}", Rnd.F(N, 70 + m, 0.5f), N)));
        }

        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }

    /// <summary>
    /// q / k / v projections of a QDQ encoder (#1710): on the int8 GEMMs; on CUDA the hand-written int8 MMA GEMM's store applies each
    /// member's group (scales, output quantize / dequantize, bias), so no elementwise launch remains after the product. #1746: on Vulkan
    /// the Slang int8 GEMM's integer form (and its split-K reduction) does the same.
    /// </summary>
    [Theory]
    [InlineData(3, 200)]
    [InlineData(3, 40)]
    [InlineData(2, 200)]
    [InlineData(3, 1)]
    [InlineData(3, 40, 2048)] // few rows, long K: split K (#1746: the reduction stores the members)
    public void QdqProjectionsRunInTheInt8GemmsStore(int members, int t, int k = K)
    {
        Gpu.Require();
        var (g, x) = QdqProjections(members, k);
        Assert.Equal(DataType.Q8_0, Assert.Single(g.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
        Assert.Equal(members, g.Nodes.Count(n => n.Op.Name == "Slice"));
        var labels = new List<string>();
        double atol = OutputScale * 1.31 * 1.01;
        Diff.Check("MatMul.qdq-int8-qkv", g, [new Step(t, 0, [(x, Rnd.F((long)t * k, 5, 2f))])], atol: atol, rtol: 1e-4, maxTokens: 256,
            what: $"T={t} K={k} members {members}",
            inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));
        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        if (Gpu.Device!.Info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred) && Sharplight.Shaders.DiagnosticSwitches.NativeMmqSlicedEpilogue)
        {
            Assert.Contains(labels, l => l.Contains($"+{members} slices fused[Div,Round,Clip,Mul,Add] native mmq", StringComparison.Ordinal));
        }
        else if (Gpu.Device.Info.Features.Contains(DeviceFeatures.MatrixInt8) && Gpu.Device.Info.Provider != CudaProvider.ProviderName && t >= 33
                 && Sharplight.Shaders.DiagnosticSwitches.MmqSlicedEpilogue)
        {
            // #1746: the Slang int8 GEMM (MM_EPI_YSPLIT) stores each member's group into the member's output, the split-K reduction too.
            string slices = $"+{members} slices fused[Div,Round,Clip,Mul,Add]";
            Assert.Contains(labels, l => l.Contains("mmq ", StringComparison.Ordinal) && l.Contains(slices, StringComparison.Ordinal));
            if (k > K && Sharplight.Shaders.DiagnosticSwitches.MmqReduceEpilogue)
            {
                Assert.Contains(labels, l => l.Contains("mmq split-k reduce fused[", StringComparison.Ordinal) && l.Contains(slices, StringComparison.Ordinal));
            }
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

    /// <summary>
    /// True when the device under test runs int8 convolutions (#1709, #1723): CUDA with int8 MMA (<c>conv_int8.cu</c>), or Vulkan with int8
    /// cooperative matrices and 32-lane subgroups (<c>conv_int8.slang</c>).
    /// </summary>
    private static bool Int8ConvAvailable
        => Sharplight.Shaders.DiagnosticSwitches.ConvInt8 && Gpu.Device!.Info.Features is var features
           && (features.Contains(DeviceFeatures.NativeGemmInt8)
               || (TestSwitches.Provider == "vulkan" && features.Contains(DeviceFeatures.MatrixInt8) && features.Contains(DeviceFeatures.SubgroupOps)
                   && Gpu.Device.Info.Capabilities.GetValueOrDefault("subgroup_size") == "32"));

    /// <summary>
    /// x [T, c, size, size] → QDQ → Conv [o, c, k, k] (int8 codes × row scales, bias, strides, pads) → ReLU → QDQ, as an ONNX QDQ CNN imports
    /// (#1709); with <paramref name="chain"/> a second 3x3 conv of that (→ ReLU → QDQ), whose input then comes from the first conv's store;
    /// <paramref name="extraOutput"/> makes the first conv's output a graph output too (its f32 values are needed, so they are stored too).
    /// </summary>
    private static (ComputeGraph Graph, Value X) QdqConvChain(int c, int size, int k, int stride, int pad, int o, bool chain, bool extraOutput)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, c, size, size);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s)
        {
            var scale = Constant($"q{s:R}", [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        float[] Weights(int rows, int row, int seed)
        {
            var codes = Rnd.F((long)rows * row, seed, 127f);
            var weights = new float[codes.Length];
            for (int r = 0; r < rows; r++)
            {
                codes[r * row] = r % 2 == 0 ? 127 : -127;
                for (int i = 0; i < row; i++)
                {
                    weights[r * row + i] = MathF.Round(codes[r * row + i]) * 0.0004f * (1 + r % 5);
                }
            }

            return weights;
        }

        var conv = b.Emit1("Conv", [Qdq(x, InputScale), tg.WF("w1", Weights(o, c * k * k, 1709), o, c, k, k), Constant("b1", Rnd.F(o, 8, 0.5f), o)],
            Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad })));
        var h = Qdq(b.Emit1("Relu", [conv]), OutputScale);
        if (!chain)
        {
            b.Output("y", h);
        }
        else
        {
            var second = b.Emit1("Conv", [h, tg.WF("w2", Weights(o, o * 9, 1710), o, o, 3, 3), Constant("b2", Rnd.F(o, 9, 0.5f), o)],
                Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
            b.Output("y", Qdq(b.Emit1("Relu", [second]), OutputScale));
            if (extraOutput)
            {
                b.Output("h", h);
            }
        }

        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }

    [Theory]
    [InlineData(3, 32, 7, 2, 3, 64, false, false, 2)] // a ResNet stem: 4-channel items (CHUNK 4)
    [InlineData(3, 30, 7, 2, 3, 64, false, false, 1)] // ... 15 x 15 outputs (#1790: 64-value K steps, the stem's 4 steps)
    [InlineData(3, 31, 7, 2, 3, 64, false, false, 1)] // ... an odd size
    [InlineData(8, 16, 3, 2, 1, 32, false, false, 2)] // stride 2 over 8-channel items
    [InlineData(4, 20, 5, 2, 2, 16, false, false, 2)] // stride 2, 5x5, even pad
    [InlineData(2, 12, 1, 2, 0, 16, false, false, 3)] // a 1x1 stride-2 conv over 4-channel items
    [InlineData(8, 16, 3, 1, 1, 32, false, false, 3)] // 8-channel items
    [InlineData(64, 14, 3, 1, 1, 64, true, false, 2)] // the second conv reads the first's int8 store only
    [InlineData(64, 14, 3, 1, 1, 64, true, true, 2)] // ... and the first's output is a graph output too
    [InlineData(64, 16, 1, 2, 0, 128, false, false, 2)] // a 1x1 stride-2 downsample
    [InlineData(256, 7, 3, 1, 1, 64, false, false, 1)] // few pixels, long K: split K
    public void QdqConvRunsOnTheInt8Conv(int c, int size, int k, int stride, int pad, int o, bool chain, bool extraOutput, int t)
    {
        Gpu.Require();
        var (g, x) = QdqConvChain(c, size, k, stride, pad, o, chain, extraOutput);
        Assert.All(g.Nodes.Where(n => n.Op.Name == "Conv"), n => Assert.True(n.Attributes.Get(StandardOps.Int8CodesAttribute, false)));
        var labels = new List<string>();
        // A sum that lands within f32 rounding of a code boundary may round to the neighbouring code on one device: one output code.
        Diff.Check("Conv.qdq-int8", g, [new Step(t, 0, [(x, Rnd.F((long)t * c * size * size, 5, 2f))])], atol: OutputScale * 1.01, rtol: 1e-4, maxTokens: 4,
            what: $"c {c} k {k} s {stride} T={t}", inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        Assert.SkipUnless(Int8ConvAvailable, "The int8 convolution runs on CUDA devices with int8 MMA and Vulkan devices with int8 cooperative matrices and "
            + "32-lane subgroups (SHARPLIGHT_CONV_INT8 not 0).");
        Assert.Equal(chain ? 2 : 1, labels.Count(l => l.StartsWith("conv ", StringComparison.Ordinal) && l.Contains(" int8", StringComparison.Ordinal)
                                                       && !l.Contains("stage", StringComparison.Ordinal)));
        // The input's QDQ group writes the first conv's int8 channels-last input itself (#1722): nothing stages it.
        Assert.DoesNotContain(labels, l => l.Contains("stage int8", StringComparison.Ordinal));
        Assert.Contains(labels, l => l.StartsWith("fused[Div,Round,Clip]", StringComparison.Ordinal) && l.Contains("int8 out only", StringComparison.Ordinal));
        if (chain && !extraOutput)
        {
            Assert.Contains(labels, l => l.StartsWith("conv ", StringComparison.Ordinal) && l.Contains("int8 out only", StringComparison.Ordinal));
        }

        // Space-to-depth only for a stem with a max pool in its store (#1904; QdqStemPoolReadsTheConvsInt8Codes).
        Assert.DoesNotContain(labels, l => l.Contains(" s2d", StringComparison.Ordinal));
    }

    /// <summary>
    /// A ResNet stem as an ONNX QDQ file imports it (#1735): x [T, 3, size, size] → QDQ → 7x7 stride-2 conv (64 channels) → ReLU → QDQ →
    /// 3x3 stride-2 max pool → QDQ → 3x3 conv → ReLU → QDQ; with <paramref name="residual"/> the pool's dequantized QDQ is a graph output too
    /// (layer1's identity shortcut reads it), so its f32 values are stored beside the int8 codes. With <paramref name="shortcut"/> the 3x3
    /// conv is the first of an identity block as in ResNet-18's layer1: → ReLU → QDQ → 3x3 conv → QDQ, + the pool's QDQ → ReLU → QDQ.
    /// </summary>
    private static (ComputeGraph Graph, Value X) QdqStemPool(int size, bool residual, bool shortcut = false)
    {
        const int O = 64;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, 3, size, size);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s)
        {
            var scale = Constant($"q{s:R}", [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        float[] Weights(int rows, int row, int seed)
        {
            var codes = Rnd.F((long)rows * row, seed, 127f);
            var weights = new float[codes.Length];
            for (int r = 0; r < rows; r++)
            {
                codes[r * row] = r % 2 == 0 ? 127 : -127;
                for (int i = 0; i < row; i++)
                {
                    weights[r * row + i] = MathF.Round(codes[r * row + i]) * 0.0004f * (1 + r % 5);
                }
            }

            return weights;
        }

        var stem = b.Emit1("Conv", [Qdq(x, InputScale), tg.WF("w1", Weights(O, 3 * 49, 1735), O, 3, 7, 7), Constant("b1", Rnd.F(O, 8, 0.5f), O)],
            Attributes.From(("strides", new long[] { 2, 2 }), ("pads", new long[] { 3, 3, 3, 3 })));
        var pooled = b.Emit1("Pool", [Qdq(b.Emit1("Relu", [stem]), OutputScale)], Attributes.From(("kernel", new long[] { 3, 3 }),
            ("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 }), ("mode", "max")));
        var h = Qdq(pooled, OutputScale);
        var conv = b.Emit1("Conv", [h, tg.WF("w2", Weights(O, O * 9, 1736), O, O, 3, 3), Constant("b2", Rnd.F(O, 9, 0.5f), O)],
            Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
        var y = Qdq(b.Emit1("Relu", [conv]), OutputScale);
        if (shortcut)
        {
            var second = b.Emit1("Conv", [y, tg.WF("w3", Weights(O, O * 9, 1737), O, O, 3, 3), Constant("b3", Rnd.F(O, 10, 0.5f), O)],
                Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
            y = Qdq(b.Emit1("Relu", [b.Add(Qdq(second, 0.04f), h)]), OutputScale);
        }

        b.Output("y", y);
        if (residual)
        {
            b.Output("h", h);
        }

        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }

    [Theory]
    [InlineData(32, true, 2, true)]
    [InlineData(32, false, 3, true)] // #1931: the pooled codes only the conv reads: the pool stores only their int8 form
    [InlineData(28, true, 1, true)] // 49 pool pixels: the last 8-pixel group is partial
    [InlineData(30, true, 2, true)] // 15 x 15 stem outputs, 8 x 8 pooled: the last pool windows' taps reach past the stem's output
    [InlineData(64, true, 2, true)] // 16 x 16 pooled: CUDA's pooled blocks (#1904) split the pooled rows and columns, partial at the end
    [InlineData(64, false, 1, true)]
    [InlineData(31, true, 1, true)] // an odd image: the stem reads it without space-to-depth, the pool still in its store
    [InlineData(32, true, 2, false)] // SHARPLIGHT_QDQ_POOLED_CODES=0: the post-pool QDQ group folds the pool (#1735)
    [InlineData(32, false, 3, false)]
    [InlineData(31, true, 1, false)]
    public void QdqStemPoolReadsTheConvsInt8Codes(int size, bool residual, int t, bool pooledCodes)
    {
        Gpu.Require();
        var before = QuantizedProducts.PooledCodesOverride.Value;
        QuantizedProducts.PooledCodesOverride.Value = pooledCodes;
        try
        {
            StemPoolReadsTheConvsInt8Codes(size, residual, t, pooledCodes);
        }
        finally
        {
            QuantizedProducts.PooledCodesOverride.Value = before;
        }
    }

    private static void StemPoolReadsTheConvsInt8Codes(int size, bool residual, int t, bool pooledCodes)
    {
        var (g, x) = QdqStemPool(size, residual);
        // The pool reads the stem's codes (QuantizedProducts pools them and scales after); with #1929 its output is the codes the conv reads.
        var pool = Assert.Single(g.Nodes, n => n.Op.Name == "Pool");
        Assert.True(QuantizedProducts.IsInt8(pool.Inputs[0]));
        Assert.Equal(pooledCodes, QuantizedProducts.IsInt8(pool.Output));
        Assert.Equal(pooledCodes, g.Nodes.Any(n => n.Op.Name == "Conv" && n.Inputs[0] == pool.Output));
        var labels = new List<string>();
        Diff.Check("Pool.qdq-int8", g, [new Step(t, 0, [(x, Rnd.F((long)t * 3 * size * size, 5, 2f))])], atol: OutputScale * 1.01, rtol: 1e-4, maxTokens: 4,
            what: $"size {size} residual {residual} T={t} pooled codes {pooledCodes}",
            inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        Assert.SkipUnless(Int8ConvAvailable, "The int8 convolution runs on CUDA devices with int8 MMA and Vulkan devices with int8 cooperative matrices and "
            + "32-lane subgroups (SHARPLIGHT_CONV_INT8 not 0).");
        // #1735: the stem conv stores only the int8 codes, the pool runs inside the QDQ group after it, reading them, and nothing stages.
        Assert.DoesNotContain(labels, l => l.Contains("stage int8", StringComparison.Ordinal));
        Assert.DoesNotContain(labels, l => l.StartsWith("pool ", StringComparison.Ordinal));
        if (TestSwitches.Provider == "cuda" && Sharplight.Shaders.DiagnosticSwitches.ConvInt8PoolConv)
        {
            // #1904: the pool and its QDQ run in the stem's store, which writes only the pooled codes (and the f32 residual where it is an output).
            // The stem reads the image space-to-depth (stride 1 over 16 channels, 16-byte copies) where its size is even.
            Assert.Contains(labels, l => l.StartsWith("conv ", StringComparison.Ordinal) && l.Contains("[3→64", StringComparison.Ordinal)
                                         && l.Contains(size % 2 == 0 && Sharplight.Shaders.DiagnosticSwitches.ConvInt8SpaceToDepth ? " s2d +pool 3x3 s2" : "int8 +pool 3x3 s2", StringComparison.Ordinal) && l.Contains(residual ? "+int8 codes out" : "int8 out only", StringComparison.Ordinal));
            Assert.DoesNotContain(labels, l => l.StartsWith("Pool", StringComparison.Ordinal));
            return;
        }

        Assert.Contains(labels, l => l.StartsWith("conv ", StringComparison.Ordinal) && l.Contains("[3→64", StringComparison.Ordinal)
                                     && l.Contains("int8 out only", StringComparison.Ordinal));
        // The post-pool codes are stored only in their int8 form (the dequantized residual, a separate value, in f32 where it is an output);
        // #1931: pooled codes without a dequantized reader by the pool alone.
        Assert.Contains(labels, l => l.StartsWith(pooledCodes && !residual ? "Pool int8" : "Pool+fused[", StringComparison.Ordinal)
                                     && l.Contains("int8 out only", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(32, 2)]
    [InlineData(64, 1)]
    [InlineData(31, 3)]
    public void QdqStemPoolShortcutReadsThePooledCodes(int size, int t)
    {
        Gpu.Require();
        // #1931 (ResNet-18's stem + layer1): the pooled codes are the first conv's input and, dequantized in the second conv's store, the
        // identity shortcut. The pool (CUDA: the stem's store) writes the codes' int8 form; CUDA's shortcut reads that form (#1924), so the
        // pooled f32 values are never stored there; Vulkan stores them beside the codes.
        var before = QuantizedProducts.PooledCodesOverride.Value;
        QuantizedProducts.PooledCodesOverride.Value = true;
        try
        {
            StemPoolShortcutReadsThePooledCodes(size, t);
        }
        finally
        {
            QuantizedProducts.PooledCodesOverride.Value = before;
        }
    }

    private static void StemPoolShortcutReadsThePooledCodes(int size, int t)
    {
        var (g, x) = QdqStemPool(size, false, shortcut: true);
        var pool = Assert.Single(g.Nodes, n => n.Op.Name == "Pool");
        Assert.True(QuantizedProducts.IsInt8(pool.Output));
        var labels = new List<string>();
        Diff.Check("Pool.qdq-int8-shortcut", g, [new Step(t, 0, [(x, Rnd.F((long)t * 3 * size * size, 5, 2f))])], atol: OutputScale * 4.01, rtol: 1e-4, maxTokens: 4,
            what: $"size {size} T={t}", inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        Assert.SkipUnless(Int8ConvAvailable, "The int8 convolution runs on CUDA devices with int8 MMA and Vulkan devices with int8 cooperative matrices and "
            + "32-lane subgroups (SHARPLIGHT_CONV_INT8 not 0).");
        Assert.DoesNotContain(labels, l => l.Contains("stage int8", StringComparison.Ordinal));
        Assert.DoesNotContain(labels, l => l.StartsWith("pool ", StringComparison.Ordinal));
        bool cuda = TestSwitches.Provider == "cuda";
        bool fromCodes = cuda && Sharplight.Shaders.DiagnosticSwitches.ConvInt8ResidualCodes;
        Assert.Equal(fromCodes, labels.Any(l => l.Contains("Add", StringComparison.Ordinal) && l.Contains("residual from codes", StringComparison.Ordinal)));
        if (cuda && Sharplight.Shaders.DiagnosticSwitches.ConvInt8PoolConv)
        {
            Assert.Contains(labels, l => l.StartsWith("conv ", StringComparison.Ordinal) && l.Contains("[3→64", StringComparison.Ordinal)
                                         && l.Contains("+pool 3x3 s2 fused[]", StringComparison.Ordinal)
                                         && l.Contains(fromCodes ? "int8 out only" : "+int8 codes out", StringComparison.Ordinal));
            return;
        }

        Assert.Contains(labels, l => l.StartsWith(fromCodes ? "Pool int8 out only" : "Pool +int8 out", StringComparison.Ordinal));
    }

    /// <summary>
    /// The first block of a ResNet stage as an ONNX QDQ file imports it (#1722): x → QDQ → 3x3 conv → ReLU → QDQ → 3x3 conv → QDQ, plus a 1x1
    /// shortcut conv of the same QDQ input → QDQ; their sum → QDQ → ReLU → QDQ is both the next block's input codes (a third 3x3 conv) and its
    /// dequantized residual (here a graph output).
    /// </summary>
    private static (ComputeGraph Graph, Value X) QdqResidualBlock(int c, int size, int o)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, c, size, size);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s)
        {
            var scale = Constant($"q{s:R}", [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        float[] Weights(int rows, int row, int seed)
        {
            var codes = Rnd.F((long)rows * row, seed, 127f);
            var weights = new float[codes.Length];
            for (int r = 0; r < rows; r++)
            {
                for (int i = 0; i < row; i++)
                {
                    weights[r * row + i] = MathF.Round(codes[r * row + i]) * 0.0002f * (1 + r % 5);
                }
            }

            return weights;
        }

        Value Conv(string name, Value input, int inputs, int kernel, int seed)
            => b.Emit1("Conv", [input, tg.WF(name, Weights(o, inputs * kernel * kernel, seed), o, inputs, kernel, kernel), Constant(name + ".b", Rnd.F(o, seed + 1, 0.5f), o)],
                Attributes.From(("pads", new long[] { kernel / 2, kernel / 2, kernel / 2, kernel / 2 })));

        var input = Qdq(x, InputScale);
        // The shortcut first, so the main path's second conv is the last one scheduled and takes the sum as its store epilogue.
        var shortcut = Qdq(Conv("wd", input, c, 1, 1726), 0.03f);
        var main = Qdq(Conv("w2", Qdq(b.Emit1("Relu", [Conv("w1", input, c, 3, 1722)]), OutputScale), o, 3, 1724), 0.04f);
        var h = Qdq(b.Emit1("Relu", [Qdq(b.Add(main, shortcut), 0.06f)]), OutputScale);
        b.Output("y", Qdq(b.Emit1("Relu", [Conv("w3", h, o, 3, 1728)]), OutputScale));
        b.Output("h", h);
        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }

    [Theory]
    [InlineData(64, 14, 64, 2, true)] // 9 K steps: no split, the residual group is the last conv's store epilogue (+int8 codes out)
    [InlineData(64, 7, 256, 1, false)] // few pixels, long K: the conv splits K at every batch, so the group is its own launch writing the codes
    public void QdqResidualBlockWritesTheInt8CodesOnce(int c, int size, int o, int t, bool epilogue)
    {
        Gpu.Require();
        var (g, x) = QdqResidualBlock(c, size, o);
        Assert.All(g.Nodes.Where(n => n.Op.Name == "Conv"), n => Assert.True(n.Attributes.Get(StandardOps.Int8CodesAttribute, false)));
        var labels = new List<string>();
        // A sum within f32 rounding of a code boundary may round to the neighbouring code on one device; through the block that moves an
        // output by a few codes.
        Diff.Check("Conv.qdq-int8-residual", g, [new Step(t, 0, [(x, Rnd.F((long)t * c * size * size, 5, 2f))])], atol: OutputScale * 4.01, rtol: 1e-4, maxTokens: 4,
            what: $"c {c} o {o} size {size} T={t}", inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        Assert.SkipUnless(Int8ConvAvailable, "The int8 convolution runs on CUDA devices with int8 MMA and Vulkan devices with int8 cooperative matrices and "
            + "32-lane subgroups (SHARPLIGHT_CONV_INT8 not 0).");
        Assert.DoesNotContain(labels, l => l.Contains("stage int8", StringComparison.Ordinal));
        Assert.Equal(epilogue, labels.Any(l => l.Contains("+int8 codes out", StringComparison.Ordinal)));
        Assert.Equal(!epilogue, labels.Any(l => l.StartsWith("fused[", StringComparison.Ordinal) && l.Contains("Add", StringComparison.Ordinal)
                                                && l.Contains("int8 out only", StringComparison.Ordinal)));
    }

    /// <summary>
    /// An identity residual block as ResNet's QDQ files have it (#1924): x → QDQ → 3x3 conv → ReLU → QDQ = h0 (codes for the block's first
    /// conv, dequantized for its shortcut); h0 → conv → ReLU → QDQ → conv → QDQ, + h0 → ReLU → QDQ = h1 (an output, and the codes of a last
    /// conv → ReLU → QDQ = y). The second conv's store reads the shortcut h0 as its int8 codes times the scale.
    /// </summary>
    private static (ComputeGraph Graph, Value X) QdqIdentityBlock(int c, int size, int o)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, c, size, size);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s)
        {
            var scale = Constant($"q{s:R}", [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        float[] Weights(int rows, int row, int seed)
        {
            var codes = Rnd.F((long)rows * row, seed, 127f);
            var weights = new float[codes.Length];
            for (int r = 0; r < rows; r++)
            {
                for (int i = 0; i < row; i++)
                {
                    weights[r * row + i] = MathF.Round(codes[r * row + i]) * 0.0002f * (1 + r % 5);
                }
            }

            return weights;
        }

        Value Conv(string name, Value input, int inputs, int seed)
            => b.Emit1("Conv", [input, tg.WF(name, Weights(o, inputs * 9, seed), o, inputs, 3, 3), Constant(name + ".b", Rnd.F(o, seed + 1, 0.5f), o)],
                Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));

        var h0 = Qdq(b.Emit1("Relu", [Conv("w0", Qdq(x, InputScale), c, 1924)]), OutputScale);
        var main = Qdq(Conv("w2", Qdq(b.Emit1("Relu", [Conv("w1", h0, o, 1926)]), OutputScale), o, 1928), 0.04f);
        var h1 = Qdq(b.Emit1("Relu", [b.Add(main, h0)]), OutputScale);
        b.Output("y", Qdq(b.Emit1("Relu", [Conv("w3", h1, o, 1930)]), OutputScale));
        b.Output("h", h1);
        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }

    [Theory]
    [InlineData(16, 14, 64, false)] // 9 K steps: no split at any batch, so h0's producer stores only its codes
    [InlineData(16, 32, 128, true)] // 18 K steps: on 128 SMs the second conv splits K at 1 sequence (its group a separate launch reading h0 as f32), not at 4
    public void QdqIdentityResidualReadsTheShortcutCodes(int c, int size, int o, bool twoBatches)
    {
        Gpu.Require();
        var (g, x) = QdqIdentityBlock(c, size, o);
        Assert.All(g.Nodes.Where(n => n.Op.Name == "Conv"), n => Assert.True(n.Attributes.Get(StandardOps.Int8CodesAttribute, false)));
        var labels = new List<string>();
        Step At(int t) => new(t, 0, [(x, Rnd.F((long)t * c * size * size, 5 + t, 2f))]);
        Diff.Check("Conv.qdq-int8-identity", g, twoBatches ? [At(1), At(4)] : [At(2)], atol: OutputScale * 4.01, rtol: 1e-4, maxTokens: 4,
            what: $"c {c} o {o} size {size}", inspect: model => labels.AddRange(model.Segments.SelectMany(s => ConvChannelsLastTests.LaunchLabels(s) ?? [])));

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", labels));
        Assert.SkipUnless(Int8ConvAvailable && TestSwitches.Provider == "cuda" && Sharplight.Shaders.DiagnosticSwitches.ConvInt8ResidualCodes,
            "The residual from codes is CUDA's conv_int8.cu (SHARPLIGHT_CONV_INT8_RESIDUAL_CODES not 0).");
        Assert.Contains(labels, l => l.StartsWith("conv ", StringComparison.Ordinal) && l.Contains("Add", StringComparison.Ordinal)
                                     && l.Contains("residual from codes", StringComparison.Ordinal));
        if (!twoBatches)
        {
            Assert.Contains(labels, l => l.StartsWith("conv ", StringComparison.Ordinal) && l.Contains("int8 codes out only", StringComparison.Ordinal));
        }
    }

    /// <summary>
    /// The launches of a LayerNorm → QDQ → int8 product layer per step, lowered without a device for a Vulkan target with int8 matrices
    /// (#1702): from the int8 GEMMs' first row (33) the LayerNorm, the codes and their q8_1 rows are one row kernel and nothing quantizes
    /// or converts the codes; below it the GEMM's f16 path converts them (17-32 rows: the row kernel's f16 copy) and the int-dot rows
    /// quantize them themselves.
    /// </summary>
    [Fact]
    public void LayerNormCodesWriteTheInt8GemmsRows()
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.IntegerQ8Copy && Sharplight.Shaders.DiagnosticSwitches.LayerNormHead, "SHARPLIGHT_INTEGER_Q8_COPY=0 or SHARPLIGHT_LAYERNORM_HEAD=0");
        var (g, x, _) = QdqLayer(outputQdq: true, residual: false, layerNorm: true);
        var y = g.Outputs["y"];
        var segment = new GraphSegment { Graph = g, Index = 0, Nodes = g.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Target = ShaderTarget.SpirV,
            Features = new HashSet<string>
            {
                DeviceFeatures.MatrixF16, DeviceFeatures.MatrixInt8, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot,
            },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            SubgroupSize = 32,
            Compile = new CompileOptions { MaxTokens = 256 },
        });

        List<string> Launched(long rows)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows, [WellKnown.RowInvariantStepSymbol] = 0 });
            return [.. program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name)];
        }

        foreach (long rows in new long[] { 33, 200 })
        {
            var names = Launched(rows);
            string all = string.Join(", ", names);
            Assert.True(names.Count(n => n.StartsWith("LayerNorm+fused[Div,Round,Clip]", StringComparison.Ordinal)) == 1, $"{rows} rows: {all}");
            Assert.True(names.Any(n => n.Contains("mmq", StringComparison.Ordinal)), $"{rows} rows: {all}");
            Assert.False(names.Any(n => n.Contains("x→", StringComparison.Ordinal) || n.Contains("f16 range", StringComparison.Ordinal)
                                        || n.StartsWith("layernorm ", StringComparison.Ordinal)), $"{rows} rows: {all}");
        }

        Assert.Contains(Launched(4), n => n.Contains("x→int8 q8", StringComparison.Ordinal));
    }

    private const int AttentionHeads = 4;
    private const int AttentionHeadSize = 64;
    private const int AttentionHidden = AttentionHeads * AttentionHeadSize;
    private const int AttentionTokens = 197;

    /// <summary>
    /// A QDQ encoder's attention and o projection (#1715): x [T, 3 · 256] → q, k, v slices → 4 heads of 64 → bidirectional attention →
    /// [T, 256] → QDQ → MatMul (int8 codes × row scales) → + bias, for up to <paramref name="batch"/> sequences of <paramref name="tokens"/>
    /// rows (one sequence of T rows for 1).
    /// </summary>
    private static (ComputeGraph Graph, Value X) QdqAttentionLayer(int batch, int tokens)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", tokens == 1 ? TG.T : TG.T * tokens, 3 * AttentionHidden);
        Value Part(int i) => b.Reshape(b.Slice(x, -1, i * AttentionHidden, AttentionHidden), 0, AttentionHeads, AttentionHeadSize);
        var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(AttentionHeadSize)) };
        if (batch > 1 && tokens > 1)
        {
            attributes.Add((BatchedAttention.RowsAttribute, (long)tokens));
            attributes.Add((BatchedAttention.KeysAttribute, (long)tokens));
        }

        var a = b.Reshape(b.Emit1("Attention", [Part(0), Part(1), Part(2)], Attributes.From([.. attributes])), 0, AttentionHidden);
        var scale = b.Constant("qa", DataType.F32, new Shape([1]), BitConverter.GetBytes(InputScale));
        var codes = b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", a, scale)])], Attributes.From(("min", -128f), ("max", 127f)));
        var weightCodes = Rnd.F((long)AttentionHidden * AttentionHidden, 1715, 127f);
        var weights = new float[weightCodes.Length];
        for (int r = 0; r < AttentionHidden; r++)
        {
            float rowScale = 0.0005f * (1 + r % 7);
            for (int c = 0; c < AttentionHidden; c++)
            {
                weights[r * AttentionHidden + c] = MathF.Round(weightCodes[r * AttentionHidden + c]) * rowScale;
            }
        }

        var y = b.Add(b.MatMul(b.Mul(codes, scale), tg.WF("wo", weights, AttentionHidden, AttentionHidden)), tg.Const("bo", Rnd.F(AttentionHidden, 7, 0.5f), AttentionHidden));
        b.Output("y", y);
        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }

    /// <summary>
    /// The lowering (SPIR-V with int8 matrices and the MMA fragment layout, fast matrix precision): at the int8 GEMMs' steps the attention
    /// runs its <c>O_Q8</c> launch (codes only) and neither its f32 launch, the codes' group nor a quantization of the GEMM's own. One
    /// sequence of 1,024 rows (64 blocks of 4 heads on 128 compute units) splits each block's keys into ranges (#1741): fe writes partials
    /// and the combine merging them writes the codes.
    /// </summary>
    /// <param name="batch">Sequences (rows of one sequence when <paramref name="tokens"/> is 1).</param>
    /// <param name="tokens">Rows per sequence.</param>
    [Theory]
    [InlineData(8, AttentionTokens)]
    [InlineData(1024, 1)]
    public void AttentionWritesTheInt8GemmsCodes(int batch, int tokens)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionQ8Output && Sharplight.Shaders.DiagnosticSwitches.IntegerQ8Copy,
            "SHARPLIGHT_ATTN_Q8_OUT=0 or SHARPLIGHT_INTEGER_Q8_COPY=0");
        var (g, x) = QdqAttentionLayer(batch, tokens);
        Assert.Equal(DataType.Q8_0, Assert.Single(g.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
        var segment = new GraphSegment { Graph = g, Index = 0, Nodes = g.Nodes, Inputs = [x], Outputs = [g.Outputs["y"]], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Target = ShaderTarget.SpirV,
            Features = new HashSet<string>
            {
                DeviceFeatures.MatrixF16, DeviceFeatures.MatrixInt8, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps,
                DeviceFeatures.IntDot,
            },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            SubgroupSize = 32,
            Compile = new CompileOptions { MaxTokens = batch, MatrixPrecision = MatrixPrecision.Fast },
        });

        List<string> Launched(long batch)
        {
            var bindings = new Bindings(new Dictionary<string, long> { ["T"] = batch, [WellKnown.RowInvariantStepSymbol] = 0 });
            return [.. program.Launches.Where(l => l.Select(bindings) is not null).Select(l => l.Name)];
        }

        var names = Launched(batch);
        string all = string.Join("; ", names);
        bool keyRanges = tokens == 1;
        Assert.True(names.Count(n => n.StartsWith("attention ", StringComparison.Ordinal)) == (keyRanges ? 2 : 1), all);
        Assert.Contains(names, n => n.Contains("→int8 q8", StringComparison.Ordinal) && n.StartsWith("attention ", StringComparison.Ordinal)
                                    && n.Contains(" combine ", StringComparison.Ordinal) == keyRanges);
        Assert.Contains(names, n => n.Contains("mmq", StringComparison.Ordinal));
        Assert.DoesNotContain(names, n => n.Contains("fused[Div,Round,Clip]", StringComparison.Ordinal) || n.Contains("quantize_q8_1", StringComparison.Ordinal)
                                          || n.Contains("x→int8 q8", StringComparison.Ordinal));
    }

    /// <summary>
    /// The layer on the device under test (fast matrix precision) against the CPU's f32 oracle: images at batch 1 and 8, one sequence of 5
    /// rows (matvecs: the codes' group runs) and of 120 rows. A code may move by one where the GPU's attention output lands on
    /// the other side of a rounding boundary than the CPU's (one step of the input scale times a weight). The launches show whether the
    /// attention wrote the codes. One sequence of 600 / 1,100 rows (40 / 72 blocks of 4 heads) splits the keys into ranges on GPUs with
    /// more compute units than blocks, and then the combine writes the codes (#1741).
    /// </summary>
    [Theory]
    [InlineData(1, AttentionTokens)]
    [InlineData(8, AttentionTokens)]
    [InlineData(5, 1)]
    [InlineData(120, 1)]
    [InlineData(600, 1)]
    [InlineData(1100, 1)]
    public void AttentionCodesMatchCpu(int batch, int tokens)
    {
        Gpu.Require();
        var (g, x) = QdqAttentionLayer(batch, tokens);
        ICompiledSegment? segment = null;
        Diff.Check("Attention.qdq-int8", g, [new Step(batch, 0, (x, Rnd.F((long)batch * tokens * 3 * AttentionHidden, 1715, 2f)))], atol: 3e-2, rtol: 1e-2,
            maxTokens: batch, precision: MatrixPrecision.Fast, what: $"b={batch} tokens={tokens}", inspect: m =>
            {
                segment = m.Segments[0];
                ConvChannelsLastTests.SetProfile(segment);
            });
        var features = Gpu.Device!.Info.Features;
        bool int8Matrices = features.Contains(DeviceFeatures.MatrixInt8) || features.Contains(DeviceFeatures.NativeGemmInt8);
        if (Sharplight.Shaders.DiagnosticSwitches.AttentionQ8Output && Sharplight.Shaders.DiagnosticSwitches.IntegerQ8Copy && int8Matrices
            && features.Contains(DeviceFeatures.MatrixF16) && segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            string all = string.Join("; ", names);
            TestContext.Current.SendDiagnosticMessage(all);
            bool written = names.Any(n => n.Contains("→int8 q8", StringComparison.Ordinal) && n.StartsWith("attention ", StringComparison.Ordinal));
            Assert.True(written || batch * tokens < 8 * AttentionTokens, all);
            Assert.False(written && batch * tokens <= 8, all);
            Assert.True(names.Any(n => n.Contains("fused[Div,Round,Clip]", StringComparison.Ordinal)) == !written, all);
            bool keyRanges = names.Any(n => n.StartsWith("attention ", StringComparison.Ordinal) && n.Contains(" combine ", StringComparison.Ordinal));
            Assert.True(!written || !keyRanges || names.Any(n => n.Contains(" combine →int8 q8", StringComparison.Ordinal)), all);
        }
    }
}
