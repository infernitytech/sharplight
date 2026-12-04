using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Block-split activation rows (#429, <c>SHARPLIGHT_GEMM_SPLIT_COPY</c>): lowered for CUDA through NVRTC without a device (which also
/// compiles every kernel to PTX), a GELU-fused split-f16 GEMM and its split-K reduction write the next split-f16 GEMM's x as block-split
/// rows, and that GEMM reads them instead of a split pass (whose block form, <c>split_blocks</c>, only covers other row counts). SPIR-V
/// does the same on <see cref="DeviceFeatures.MatrixMmaLayout"/> devices (#834; slangc compiles the Y_SPLIT / X_BLOCKS kernels) and
/// keeps the row-split pass elsewhere. Under fast matrix precision the rows are block-scaled hi parts (#835).
/// </summary>
public sealed class GemmSplitCopyCodeTests
{
    [Theory]
    [InlineData(true, false, false, true)]
    [InlineData(false, false, false, false)]
    [InlineData(false, true, false, true)]
    [InlineData(true, false, true, true)]
    [InlineData(false, false, true, false)]
    [InlineData(false, true, true, true)]
    public void GeluGemmWritesBlockSplitRows(bool cuda, bool mmaLayout, bool fast, bool expected)
    {
        Assert.SkipWhen(cuda && NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var tg = new TG();
        var x = tg.InF("x", TG.T, 768);
        var h = tg.B.Unary("Gelu", tg.B.MatMul(x, tg.Const("w1", Rnd.F(3072L * 768, 2, 0.05f), 3072, 768)));
        var y = tg.B.MatMul(h, tg.Const("w2", Rnd.F(768L * 3072, 3, 0.03f), 768, 3072));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps };
        if (mmaLayout)
        {
            features.Add(DeviceFeatures.MatrixMmaLayout);
        }

        var program = GraphLowerer.Lower(segment, cuda ? new SlangCompiler(new NvrtcTranslator(120)) : new SlangCompiler(), new LoweringOptions
        {
            Target = cuda ? ShaderTarget.Ptx : ShaderTarget.SpirV,
            Features = features,
            MaxSharedMemory = 49152,
            ComputeUnits = 82,
            Compile = new CompileOptions { MaxTokens = 1576, MatrixPrecision = fast ? MatrixPrecision.Fast : MatrixPrecision.Strict },
        });

        string launches = string.Join("; ", program.Launches.Select(l => l.Name));
        Assert.True(launches.Contains("→block-split", StringComparison.Ordinal) == expected, launches);
        // Fast matrix precision (#835): block-scaled rows (hi parts only) instead of the scaled split pass.
        string rows = fast ? "scaled f16" : "split f16", blocks = fast ? "block-scaled f16" : "block-split f16";
        Assert.True(launches.Contains($"[3072→768] f32 x→{rows}", StringComparison.Ordinal) == !expected, launches);
        Assert.True(launches.Contains($"[3072→768] f32 x→{blocks}", StringComparison.Ordinal) == expected, launches);
    }
}
