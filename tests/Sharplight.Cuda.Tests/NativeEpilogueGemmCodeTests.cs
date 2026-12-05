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
}
