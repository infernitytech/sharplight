using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #1823: gemm_cm2's three-product split-f16 GEMM on f32 weights (<see cref="MatrixPrecision.Strict"/>) splits the f32 weights while
/// staging them (<c>W_F32</c>), so the lowering declares only the row scales beside the f32 weights, not a host-split hi / lo copy of the
/// same size (the f32 weights were held twice: MusicGen melody large's 9.1 GiB decoder took 19.55 GB). Lowered without a device for
/// CUDA (NVRTC, which also compiles the kernels to PTX) and SPIR-V. Fast matrix precision keeps its host copy (hi parts, half the bytes).
/// </summary>
public sealed class SplitWeightsOnLoadCodeTests
{
    [Theory]
    [InlineData(true, MatrixPrecision.Strict)]
    [InlineData(false, MatrixPrecision.Strict)]
    [InlineData(true, MatrixPrecision.Fast)]
    [InlineData(false, MatrixPrecision.Fast)]
    public void F32WeightsAreHeldOnce(bool cuda, MatrixPrecision precision)
    {
        Assert.SkipWhen(cuda && NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        const int K = 1024, N = 2048;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var y = tg.B.MatMul(x, tg.Const("w", Rnd.F((long)N * K, 2, 0.03f), N, K));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, cuda ? new SlangCompiler(new NvrtcTranslator(89)) : new SlangCompiler(), new LoweringOptions
        {
            Target = cuda ? ShaderTarget.Ptx : ShaderTarget.SpirV,
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            Compile = new CompileOptions { MaxTokens = 2048, MatrixPrecision = precision },
        });

        string launches = string.Join("; ", program.Launches.Select(l => l.Name));
        var weights = program.Buffers.Where(b => b.Kind == BufferKind.Weight).ToList();
        string held = string.Join("; ", weights);
        Assert.Contains(weights, b => b.Name.EndsWith(":split-scale", StringComparison.Ordinal));
        if (precision == MatrixPrecision.Strict)
        {
            Assert.DoesNotContain(weights, b => b.Name.Contains(":split-f16", StringComparison.Ordinal));
            Assert.True(weights.Sum(b => b.Bytes) <= 4L * N * K + 4L * N, held);
            Assert.Contains("x→split f16", launches, StringComparison.Ordinal);
        }
        else
        {
            Assert.Contains(weights, b => b.Name.Contains(":scaled-f16", StringComparison.Ordinal));
        }
    }
}
