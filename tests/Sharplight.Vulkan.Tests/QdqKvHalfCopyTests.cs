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
/// The f16 K / V rows of a QDQ encoder's merged q / k / v projection (#1940): the Slang int8 GEMM's sliced store (<c>MM_EPI_YSPLIT</c>,
/// #1746) and its split-K reduction write the k and v members, which bidirectional attention reads only, as f16 rows
/// (<c>MM_EPI_YSPLIT_H</c>, launch label "→f16 k/v") and skip their f32 rows once every reader takes them (<c>MM_EPI_YSPLIT_HO</c>), so
/// <c>fe</c> reads an f16 cache as with an fp32 file's fused projection (#1705) instead of f32 K / V. At the steps the GEMM does not serve
/// (few rows), the members' own launches run and a conversion writes the copy ("→f16 k/v rows"). On CUDA the hand-written int8 GEMM's
/// sliced store writes the copies the same way (<c>MQN_YSPLIT_H</c> / <c>MQN_YSPLIT_HO</c>, #2429). A QDQ layer: x [T, 256] → QDQ → q / k / v
/// products (int8 codes × row scales) → output QDQ → + bias → 4 heads of 64 → attention.
/// </summary>
public sealed class QdqKvHalfCopyTests
{
    private const int Heads = 4;
    private const int HeadSize = 64;
    private const int Hidden = Heads * HeadSize;
    private const int Tokens = 197;
    private const float InputScale = 0.02f;
    private const float OutputScale = 0.02f;

    /// <summary>
    /// The lowering (SPIR-V with int8 matrices and the MMA fragment layout, fast matrix precision): at batch 8 (one GEMM store) and 1 with
    /// K = 2,048 (split K: the reduction stores the members) the GEMM's launch writes the k / v copies and selects its form without their
    /// f32 rows; one sequence of 5 rows (below the int8 GEMM) converts the members' f32 rows instead.
    /// </summary>
    /// <param name="batch">Sequences (rows of one sequence when <paramref name="tokens"/> is 1).</param>
    /// <param name="tokens">Rows per sequence.</param>
    /// <param name="k">Input width.</param>
    [Theory]
    [InlineData(8, Tokens, Hidden)]
    [InlineData(1, Tokens, 2048)]
    [InlineData(5, 1, Hidden)]
    public void ProjectionStoreWritesHalfKeysAndValues(int batch, int tokens, int k)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionKvHalfCopy && Sharplight.Shaders.DiagnosticSwitches.MmqSlicedEpilogue, "SHARPLIGHT_ATTN_KV_F16_COPY=0 or SHARPLIGHT_MMQ_SLICED_EPILOGUE=0");
        var (g, x) = Layer(batch, tokens, k);
        Assert.Equal(DataType.Q8_0, Assert.Single(g.Nodes, n => n.Op.Name == "MatMul").Inputs[1].Type);
        var segment = new GraphSegment { Graph = g, Index = 0, Nodes = g.Nodes, Inputs = [x], Outputs = [g.Outputs["o"]], DeviceSlot = 0 };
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

        var bindings = new Bindings(new Dictionary<string, long> { ["T"] = batch, [WellKnown.RowInvariantStepSymbol] = 0 });
        var selected = program.Launches.Select(l => (Launch: l, Variant: l.Select(bindings))).Where(s => s.Variant is not null).ToList();
        string all = string.Join("; ", selected.Select(s => s.Launch.Name));
        var stores = selected.Where(s => s.Launch.Name.Contains("mmq", StringComparison.Ordinal) && s.Launch.Name.Contains("→f16 k/v", StringComparison.Ordinal)
                                          && !s.Launch.Name.Contains("→f16 k/v rows", StringComparison.Ordinal)).ToList();
        bool converted = selected.Any(s => s.Launch.Name.Contains("→f16 k/v rows", StringComparison.Ordinal));
        if (batch * tokens <= 8)
        {
            Assert.True(stores.Count == 0 && converted, all);
            return;
        }

        Assert.True(stores.Count == 1 && !converted, all);
        // The store's variants come in pairs (f32 rows too, half-only); every reader took the copies, so the half-only form runs.
        Assert.True(stores[0].Launch.Variants.ToList().IndexOf(stores[0].Variant!) % 2 == 1, all);
        Assert.Equal(k > Hidden, stores[0].Launch.Name.Contains("split-k reduce", StringComparison.Ordinal));
        Assert.Contains(selected, s => s.Launch.Name.StartsWith("attention ", StringComparison.Ordinal));
    }

    /// <summary>
    /// The layer on the device under test (fast matrix precision) against the CPU's f32 oracle: images at batch 1 and 8, batch 1 with
    /// K = 2,048 (split K on most GPUs), one sequence of 5 rows (the members' own launches and the conversion) and of 120 rows. A k / v
    /// code may move by one step where the GPU's product lands on the other side of a rounding boundary than the CPU's.
    /// </summary>
    /// <param name="batch">Sequences (rows of one sequence when <paramref name="tokens"/> is 1).</param>
    /// <param name="tokens">Rows per sequence.</param>
    /// <param name="k">Input width.</param>
    [Theory]
    [InlineData(1, Tokens, Hidden)]
    [InlineData(8, Tokens, Hidden)]
    [InlineData(1, Tokens, 2048)]
    [InlineData(5, 1, Hidden)]
    [InlineData(120, 1, Hidden)]
    public void LayerMatchesCpu(int batch, int tokens, int k)
    {
        Gpu.Require();
        var (g, x) = Layer(batch, tokens, k);
        ICompiledSegment? segment = null;
        Diff.Check("Attention.qdq-kv-half-copy", g, [new Step(batch, 0, (x, Rnd.F((long)batch * tokens * k, 1940, 2f)))], atol: 2e-2, rtol: 2e-2,
            maxTokens: batch, precision: MatrixPrecision.Fast, what: $"b={batch} tokens={tokens} K={k}", inspect: m =>
            {
                segment = m.Segments[0];
                ConvChannelsLastTests.SetProfile(segment);
            });
        var features = Gpu.Device!.Info.Features;
        if (Sharplight.Shaders.DiagnosticSwitches.AttentionKvHalfCopy && Sharplight.Shaders.DiagnosticSwitches.MmqSlicedEpilogue && features.Contains(DeviceFeatures.MatrixInt8)
            && features.Contains(DeviceFeatures.MatrixMmaLayout) && Gpu.Device.Info.Provider != CudaProvider.ProviderName && segment is not null
            && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            string all = string.Join("; ", names);
            TestContext.Current.SendDiagnosticMessage(all);
            Assert.True(names.Any(n => n.Contains("→f16 k/v", StringComparison.Ordinal)), all);
        }

        // CUDA (#2429): the hand-written int8 GEMM's sliced store writes the copies attention reads too (MQN_YSPLIT_H), so no conversion
        // runs after it (#2401: one per member before; SHARPLIGHT_NATIVE_MMQ_KV_F16=0 keeps that form).
        if (Gpu.Device.Info.Provider == CudaProvider.ProviderName && segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } cudaNames
            && cudaNames.Any(n => n.Contains("slices", StringComparison.Ordinal) && n.Contains("native mmq", StringComparison.Ordinal)))
        {
            string all = string.Join("; ", cudaNames);
            TestContext.Current.SendDiagnosticMessage(all);
            bool storeWrites = Sharplight.Shaders.DiagnosticSwitches.NativeMmqKvHalfCopy;
            Assert.True(cudaNames.Any(n => n.Contains("slices", StringComparison.Ordinal) && n.Contains("native mmq", StringComparison.Ordinal)
                                           && n.Contains(" →f16 k/v", StringComparison.Ordinal)) == storeWrites, all);
            Assert.True(cudaNames.Any(n => n.Contains("→f16 k/v rows", StringComparison.Ordinal)) != storeWrites, all);
        }
    }

    /// <summary>
    /// The layer for up to <paramref name="batch"/> sequences of <paramref name="tokens"/> rows (one sequence of T rows for 1) and inputs of
    /// width <paramref name="k"/>; the optimizer merges the three products into one over the concatenated weight rows (#1710).
    /// </summary>
    private static (ComputeGraph Graph, Value X) Layer(int batch, int tokens, int k)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", tokens == 1 ? TG.T : TG.T * tokens, k);
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, float s, string name)
        {
            var scale = Constant(name, [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        var codes = Qdq(x, InputScale, "sx");
        var parts = new Value[3];
        for (int m = 0; m < 3; m++)
        {
            var w = Rnd.F((long)Hidden * k, 1940 + m, 127f);
            for (int r = 0; r < Hidden; r++)
            {
                float scale = 0.0002f * (1 + (r + m) % 5) * 256f / k;
                w[r * k] = 127;
                for (int c = 0; c < k; c++)
                {
                    w[r * k + c] = MathF.Round(w[r * k + c]) * scale;
                }
            }

            var y = Qdq(b.MatMul(codes, tg.WF($"w{m}", w, Hidden, k)), OutputScale * (1 + 0.3f * m), $"so{m}");
            parts[m] = b.Reshape(b.Add(y, Constant($"bias{m}", Rnd.F(Hidden, 70 + m, 0.5f), Hidden)), 0, Heads, HeadSize);
        }

        var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(HeadSize)) };
        if (batch > 1 && tokens > 1)
        {
            attributes.Add((BatchedAttention.RowsAttribute, (long)tokens));
            attributes.Add((BatchedAttention.KeysAttribute, (long)tokens));
        }

        b.Output("o", b.Emit1("Attention", [parts[0], parts[1], parts[2]], Attributes.From([.. attributes])));
        return (GraphOptimizer.Default.Optimize(b.Build()).Graph, x);
    }
}
