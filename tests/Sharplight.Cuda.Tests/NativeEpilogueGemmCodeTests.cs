using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// An f16 encoder's projections with their folded groups (#1691), lowered for CUDA through NVRTC without a device: static [B, T, K]
/// activations become one row axis, so the hand-written f16 GEMM serves them, with the bias + GELU and bias + residual groups in its
/// store (<c>H_EPI1</c>, every form compiling to PTX) and the lone bias row of the q / k / v-like product in its bias store
/// (an inline constant). Numbers on a device: <c>EncoderEpilogueGemmTests</c>.
/// </summary>
public sealed class NativeEpilogueGemmCodeTests
{
    [Theory]
    [InlineData(89, 8, 197)]
    [InlineData(120, 8, 197)]
    [InlineData(89, 4, 300)]
    public void EncoderProjectionsKeepTheHandWrittenGemm(int computeCapability, int batch, int tokens)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NativeGemmEpilogue && Sharplight.Shaders.DiagnosticSwitches.FlattenStaticMatMulRows
            && Sharplight.Shaders.DiagnosticSwitches.HalfWeightEpilogues && !Sharplight.Shaders.DiagnosticSwitches.NoMatMulEpilogue, "a #1691 switch is off");
        const int Hidden = 768;
        const int Inner = 3072;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", batch, tokens, Hidden);
        var qkv = b.Add(tg.Const("bq", Rnd.F(3 * Hidden, 10), 3 * Hidden), b.MatMul(x, tg.RandW("wq", DataType.F16, 0.03f, 3 * Hidden, Hidden)));
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11), Inner), b.MatMul(x, tg.RandW("w1", DataType.F16, 0.03f, Inner, Hidden)));
        var h = b.Unary("Gelu", up);
        var y = b.Add(b.Add(tg.Const("b2", Rnd.F(Hidden, 12), Hidden), b.MatMul(h, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner))), x);
        b.Output("qkv", qkv);
        b.Output("y", y);
        var graph = b.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [qkv, y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 2048, MatrixPrecision = MatrixPrecision.Fast },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        string all = string.Join("; ", names);
        // (The launches of the generated GEMMs and the groups' own launches for smaller row counts are emitted too; their conditions
        // never hold for these static rows.)
        Assert.True(names.Any(n => n.Contains($"[{Hidden}→{Inner}]", StringComparison.Ordinal) && n.Contains("native fused[Add,Gelu]", StringComparison.Ordinal)), all);
        Assert.True(names.Any(n => n.Contains($"[{Inner}→{Hidden}]", StringComparison.Ordinal) && n.Contains("native fused[Add,Add]", StringComparison.Ordinal)), all);
        Assert.True(names.Any(n => n.Contains($"[{Hidden}→{3 * Hidden}]", StringComparison.Ordinal) && n.Contains("native fused[Add]", StringComparison.Ordinal)), all);
        foreach (var variant in program.Launches.Where(l => l.Name.Contains("native fused", StringComparison.Ordinal)).SelectMany(l => l.Variants))
        {
            Assert.NotEmpty(variant.Kernel.Code);
        }
    }

    /// <summary>
    /// #1706: the choice per shape between the hand-written GEMM with the group in its store and gemm_cm2 + the group's launch. Without
    /// tensor copies (sm_89, 128 SMs) at 6,304 rows (ViT-B/16 batch 32) the bias + residual products ([3072→768], [768→768]) fill their
    /// waves badly and their group is cheap, so they leave the hand-written GEMM, while the 4x wider bias + GELU product keeps it; at 1,576
    /// rows (batch 8) the long-K [3072→768] keeps it (stream-K), the one-wave [768→768] takes gemm_cm2's K split (measured a tie). With tensor
    /// copies (sm_120) the choice does not apply.
    /// </summary>
    [Theory]
    [InlineData(89, 32, false, false)]
    [InlineData(89, 8, true, false)]
    [InlineData(120, 32, true, true)]
    public void ResidualProductsTakeGemmCm2WhereTheirWavesFillBadly(int computeCapability, int batch, bool downNative, bool outNative)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NativeGemmEpilogue && Sharplight.Shaders.DiagnosticSwitches.FlattenStaticMatMulRows
            && Sharplight.Shaders.DiagnosticSwitches.HalfWeightEpilogues && !Sharplight.Shaders.DiagnosticSwitches.NoMatMulEpilogue
            && Sharplight.Shaders.DiagnosticSwitches.NativeEpilogueChoice && Sharplight.Shaders.DiagnosticSwitches.NativeF16WaveCost
            && Sharplight.Shaders.DiagnosticSwitches.NativeF16Config is null, "a #1691 / #1706 switch is set");
        const int Hidden = 768;
        const int Inner = 3072;
        const int Tokens = 197;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", batch, Tokens, Hidden);
        var o = b.Add(b.Add(tg.Const("bo", Rnd.F(Hidden, 13), Hidden), b.MatMul(x, tg.RandW("wo", DataType.F16, 0.03f, Hidden, Hidden))), x);
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11), Inner), b.MatMul(o, tg.RandW("w1", DataType.F16, 0.03f, Inner, Hidden)));
        var h = b.Unary("Gelu", up);
        var y = b.Add(b.Add(tg.Const("b2", Rnd.F(Hidden, 12), Hidden), b.MatMul(h, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner))), o);
        b.Output("y", y);
        var graph = b.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 8192, MatrixPrecision = MatrixPrecision.Fast },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        string all = string.Join("; ", names);
        bool Native(string shape, string group) => names.Any(n => n.Contains(shape, StringComparison.Ordinal) && n.Contains($"native fused[{group}]", StringComparison.Ordinal));
        Assert.True(Native($"[{Hidden}→{Inner}]", "Add,Gelu"), all);
        Assert.Equal(downNative, Native($"[{Inner}→{Hidden}]", "Add,Add"));
        Assert.Equal(outNative, Native($"[{Hidden}→{Hidden}]", "Add,Add"));
    }

    /// <summary>
    /// #1717: a dynamic batch ([N, 197, 768], symbolic N up to 32) flattens to the symbolic row count 197·N, and #1706's choice is made per
    /// binding: on sm_89 at N = 32 (6,304 rows) the bias + residual products run gemm_cm2 (their launch condition holds, the hand-written
    /// GEMM's does not), at N = 8 the long-K [3072→768] keeps the hand-written GEMM and the [768→768] takes gemm_cm2, and at N = 1 (197 rows,
    /// below 1,024) every product runs gemm_cm2; the bias + GELU product keeps the hand-written GEMM from N = 8. With tensor copies (sm_120)
    /// every product takes the hand-written GEMM from N = 8.
    /// </summary>
    [Theory]
    [InlineData(89, 32, true, false, false)]
    [InlineData(89, 8, true, true, false)]
    [InlineData(89, 1, false, false, false)]
    [InlineData(120, 32, true, true, true)]
    [InlineData(120, 8, true, true, true)]
    [InlineData(120, 1, false, false, false)]
    public void DynamicBatchChoosesPerBinding(int computeCapability, int batch, bool upNative, bool downNative, bool outNative)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NativeGemmEpilogue && Sharplight.Shaders.DiagnosticSwitches.FlattenStaticMatMulRows
            && Sharplight.Shaders.DiagnosticSwitches.FlattenSymbolicMatMulRows
            && Sharplight.Shaders.DiagnosticSwitches.HalfWeightEpilogues && !Sharplight.Shaders.DiagnosticSwitches.NoMatMulEpilogue
            && Sharplight.Shaders.DiagnosticSwitches.NativeEpilogueChoice && Sharplight.Shaders.DiagnosticSwitches.NativeF16WaveCost
            && Sharplight.Shaders.DiagnosticSwitches.NativeF16Config is null, "a #1691 / #1706 / #1717 switch is set");
        const int Hidden = 768;
        const int Inner = 3072;
        const int Tokens = 197;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", Dim.Sym("N"), Tokens, Hidden);
        var o = b.Add(b.Add(tg.Const("bo", Rnd.F(Hidden, 13), Hidden), b.MatMul(x, tg.RandW("wo", DataType.F16, 0.03f, Hidden, Hidden))), x);
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11), Inner), b.MatMul(o, tg.RandW("w1", DataType.F16, 0.03f, Inner, Hidden)));
        var h = b.Unary("Gelu", up);
        var y = b.Add(b.Add(tg.Const("b2", Rnd.F(Hidden, 12), Hidden), b.MatMul(h, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner))), o);
        b.Output("y", y);
        var graph = b.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 8192, MatrixPrecision = MatrixPrecision.Fast, SymbolBounds = new Dictionary<string, long> { ["N"] = 32 } },
        });

        var bindings = new Bindings(new Dictionary<string, long> { ["N"] = batch });
        var running = program.Launches.Where(l => l.Variants.Any(v => v.When(bindings))).Select(l => l.Name).ToList();
        string all = string.Join("; ", running);
        // The products' launches (not their activations' f16 copy): the hand-written GEMM ("native fused[...]", its stream-K form), else gemm_cm2
        // ("... f16", "... f16 split-k", "... f16 fused[...]" with the group in its unsplit store, #1707).
        bool Runs(string shape, bool native) => running.Any(n => n.Contains(shape, StringComparison.Ordinal) && !n.Contains("x→ranged", StringComparison.Ordinal)
            && (native ? n.Contains(" native fused", StringComparison.Ordinal)
                : n.EndsWith(" f16", StringComparison.Ordinal) || n.EndsWith(" split-k", StringComparison.Ordinal) || n.Contains(" f16 fused[", StringComparison.Ordinal)));
        // The symbolic row count reaches the products: the hand-written GEMM serves some binding of each.
        Assert.Contains(program.Launches, l => l.Name.Contains($"[{Inner}→{Hidden}]", StringComparison.Ordinal) && l.Name.Contains("native fused[Add,Add]", StringComparison.Ordinal));
        foreach (var (shape, native) in new[] { ($"[{Hidden}→{Inner}]", upNative), ($"[{Inner}→{Hidden}]", downNative), ($"[{Hidden}→{Hidden}]", outNative) })
        {
            Assert.True(Runs(shape, native), $"{shape} native={native}: {all}");
            Assert.False(Runs(shape, !native), $"{shape} native={!native} also runs: {all}");
        }
    }

    /// <summary>
    /// #1708: in a pre-norm encoder layer at a fixed batch no product converts its activations itself: the LayerNorms write the row-ranged f16
    /// copies of the q / k / v-like and up products, and the up projection's <c>H_EPI1</c> store writes the down projection's (its range fixup
    /// runs after it). Only the [768→768] product, whose input is no LayerNorm's or store's, keeps its <c>to_f16_ranged</c>.
    /// </summary>
    [Theory]
    [InlineData(89, 8)]
    [InlineData(120, 8)]
    public void EncoderLayerProductsReadTheirProducersCopies(int computeCapability, int batch)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NativeGemmEpilogue && Sharplight.Shaders.DiagnosticSwitches.FlattenStaticMatMulRows
            && Sharplight.Shaders.DiagnosticSwitches.HalfWeightEpilogues && !Sharplight.Shaders.DiagnosticSwitches.NoMatMulEpilogue
            && Sharplight.Shaders.DiagnosticSwitches.LayerNormHalfCopy && Sharplight.Shaders.DiagnosticSwitches.EpilogueHalfCopy
            && Sharplight.Shaders.DiagnosticSwitches.NormHalfCopy && Sharplight.Shaders.DiagnosticSwitches.F16RangeGuard, "a #1691 / #1708 switch is off");
        const int Hidden = 768;
        const int Inner = 3072;
        const int Tokens = 197;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", batch, Tokens, Hidden);
        var ln1 = b.Emit1("LayerNorm", [x, tg.Const("ln1w", Rnd.F(Hidden, 21, 1f), Hidden), tg.Const("ln1b", Rnd.F(Hidden, 22), Hidden)], Attributes.From(("eps", 1e-6f)));
        var qkv = b.Add(tg.Const("bq", Rnd.F(3 * Hidden, 10), 3 * Hidden), b.MatMul(ln1, tg.RandW("wq", DataType.F16, 0.03f, 3 * Hidden, Hidden)));
        var o = b.Add(b.Add(tg.Const("bo", Rnd.F(Hidden, 13), Hidden), b.MatMul(x, tg.RandW("wo", DataType.F16, 0.03f, Hidden, Hidden))), x);
        var ln2 = b.Emit1("LayerNorm", [o, tg.Const("ln2w", Rnd.F(Hidden, 23, 1f), Hidden), tg.Const("ln2b", Rnd.F(Hidden, 24), Hidden)], Attributes.From(("eps", 1e-6f)));
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11), Inner), b.MatMul(ln2, tg.RandW("w1", DataType.F16, 0.03f, Inner, Hidden)));
        var h = b.Unary("Gelu", up);
        var y = b.Add(b.Add(tg.Const("b2", Rnd.F(Hidden, 12), Hidden), b.MatMul(h, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner))), o);
        b.Output("qkv", qkv);
        b.Output("y", y);
        var graph = b.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [qkv, y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 2048, MatrixPrecision = MatrixPrecision.Fast },
        });

        var bindings = new Bindings(new Dictionary<string, long>());
        var running = program.Launches.Where(l => l.Variants.Any(v => v.When(bindings))).Select(l => l.Name).ToList();
        string all = string.Join("; ", running);
        bool Converts(string shape) => running.Any(n => n.Contains(shape, StringComparison.Ordinal) && n.Contains("x→ranged", StringComparison.Ordinal));
        Assert.False(Converts($"[{Hidden}→{3 * Hidden}]"), all);
        Assert.False(Converts($"[{Hidden}→{Inner}]"), all);
        Assert.False(Converts($"[{Inner}→{Hidden}]"), all);
        Assert.True(Converts($"[{Hidden}→{Hidden}]"), all);
        Assert.Contains(running, n => n.Contains($"[{Hidden}→{Inner}]", StringComparison.Ordinal) && n.Contains("native fused[Add,Gelu] f16 copy", StringComparison.Ordinal));
        Assert.Contains(running, n => n.Contains("f16 range", StringComparison.Ordinal));
        Assert.Equal(2, running.Count(n => n.StartsWith("layernorm", StringComparison.Ordinal)));
    }
}
