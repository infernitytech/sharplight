using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The residual add of a fused <c>[Add]+RmsNorm</c> in the producing GEMM's store (#1149), lowered for CUDA through NVRTC without a device
/// (which compiles every kernel, the residual forms of <c>gemm_f16_native.cu</c>, <c>gemm_fp8_native.cu</c> and, for
/// compute capability 12.0, <c>gemm_fp8_tma.cu</c>, the f16 GEMM's tensor-copy forms and the FP4 GEMM's <c>F4_RES</c> forms, #1554): both projections of two chained sublayers run as
/// "+residual" launches, and their norms stay one launch each. Bit-identity with the plain form on a device: <c>ResidualGemmTests</c>.
/// </summary>
public sealed class ResidualGemmCodeTests
{
    [Theory]
    [InlineData(89, "bf16", 1024)]
    [InlineData(89, "f8e4m3_b128", 1024)]
    [InlineData(120, "bf16", 4096)]
    [InlineData(120, "f8e4m3_b128", 4096)]
    [InlineData(120, "nvfp4_gs", 1024)]
    [InlineData(120, "nvfp4", 4096)]
    public void ProjectionsAddTheResidualInTheirStore(int computeCapability, string format, int k)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.ResidualGemm && !Sharplight.Shaders.DiagnosticSwitches.NoMatMulEpilogue, "SHARPLIGHT_RESIDUAL_GEMM=0");
        const int Hidden = 512;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, k);
        var r = tg.InF("r", TG.T, Hidden);
        var type = DataType.Get(format);
        var s1 = b.Add(r, b.MatMul(x, tg.RandW("w1", type, 0.03f, Hidden, k)));
        var n1 = b.RmsNorm(s1, tg.RandW("nw1", DataType.F32, 1f, Hidden), 1e-6f);
        var s2 = b.Add(s1, b.MatMul(n1, tg.RandW("w2", type, 0.03f, Hidden, Hidden)));
        var n2 = b.RmsNorm(s2, tg.RandW("nw2", DataType.F32, 1f, Hidden), 1e-6f);
        b.Output("n2", n2);
        b.Output("s2", s2);
        var graph = b.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x, r], Outputs = [n2, s2], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            // The block-scaled MMAs depend on the driver (CudaDeviceProperties.Features), not only on the compute capability.
            Features = DeviceFeatures.Effective(computeCapability / 10 == 12
                ? new HashSet<string>(CudaDeviceProperties.FeaturesFor(computeCapability)) { DeviceFeatures.BlockScaledFp8, DeviceFeatures.BlockScaledFp4 }
                : CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 2048 },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        string all = string.Join("; ", names);
        Assert.True(names.Count(n => n.StartsWith($"matmul", StringComparison.Ordinal) && n.Contains("+residual", StringComparison.Ordinal)
            && n.Contains($"[{k}→{Hidden}]", StringComparison.Ordinal)) >= 1, all);
        Assert.True(names.Count(n => n.StartsWith($"matmul", StringComparison.Ordinal) && n.Contains("+residual", StringComparison.Ordinal)
            && n.Contains($"[{Hidden}→{Hidden}]", StringComparison.Ordinal)) >= 1, all);
        Assert.Equal(2, names.Count(n => n == "fused[Add]+RmsNorm"));
        // The kernels compile in the background: every residual form must compile to PTX.
        foreach (var variant in program.Launches.Where(l => l.Name.Contains("+residual", StringComparison.Ordinal)).SelectMany(l => l.Variants))
        {
            Assert.NotEmpty(variant.Kernel.Code);
        }
    }
}
