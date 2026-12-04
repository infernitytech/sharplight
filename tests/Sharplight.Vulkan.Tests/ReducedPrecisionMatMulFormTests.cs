using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Reduced precision's matmuls on constant f32 weights (#905): on devices with f16 matrix products they take fast precision's
/// single-product split-f16 GEMM (host-scaled f16 weights, <c>:scaled-f16</c>) at every grid size, the small grids of convnext-tiny /
/// ViT at batch 1 included, instead of gemm_cm2 over f32 weights converted on load (a separate f16 copy and range pass of x) or the
/// f32 SIMT GEMM. <c>SHARPLIGHT_GEMM_REDUCED_SCALED=0</c> restores that. Lowers without a device.
/// </summary>
public sealed class ReducedPrecisionMatMulFormTests
{
    [Theory]
    [InlineData(196, 384, 1536)]
    [InlineData(196, 1536, 384)]
    [InlineData(49, 3072, 768)]
    [InlineData(197, 768, 2304)]
    [InlineData(1576, 768, 3072)]
    [InlineData(25088, 96, 384)]
    public void F32WeightsTakeTheScaledSplitGemm(int rows, int k, int n)
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_GEMM_REDUCED_SCALED") == "0", "SHARPLIGHT_GEMM_REDUCED_SCALED=0 disables the form.");
        var program = Lower(rows, k, n, MatrixPrecision.Reduced, matrixF16: true);
        string launches = string.Join("; ", program.Launches.Select(l => l.Name));
        Assert.DoesNotContain("f16 range", launches, StringComparison.Ordinal);
        Assert.DoesNotContain("ranged f16", launches, StringComparison.Ordinal);
        // Every product launch (the GEMM, its split-K part) reads the host-scaled f16 weights, never the f32 ones.
        var products = program.Launches.Where(l => l.Name.StartsWith("matmul", StringComparison.Ordinal) && !l.Name.Contains("x→", StringComparison.Ordinal)
            && !l.Name.EndsWith("reduce", StringComparison.Ordinal)).ToList();
        Assert.NotEmpty(products);
        Assert.All(products, l => Assert.True(l.Reads.Any(r => r.Buffer.Name.EndsWith(":scaled-f16", StringComparison.Ordinal)), $"{l.Name}: {launches}"));
    }

    /// <summary>The single product of fast precision lowers the same weights: one derived form serves both precisions.</summary>
    [Fact]
    public void ReducedAndFastShareTheWeightForm()
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_GEMM_REDUCED_SCALED") == "0", "SHARPLIGHT_GEMM_REDUCED_SCALED=0 disables the form.");
        static string[] Weights(KernelProgram p)
            => [.. p.Buffers.Where(b => b.Kind == BufferKind.Weight).Select(b => b.Name).Order(StringComparer.Ordinal)];
        Assert.Equal(Weights(Lower(196, 384, 1536, MatrixPrecision.Fast, matrixF16: true)), Weights(Lower(196, 384, 1536, MatrixPrecision.Reduced, matrixF16: true)));
    }

    /// <summary>Devices without f16 matrix products keep their reduced-precision kernels (no split weights).</summary>
    [Fact]
    public void DevicesWithoutMatrixProductsKeepTheirForm()
    {
        var program = Lower(196, 384, 1536, MatrixPrecision.Reduced, matrixF16: false);
        Assert.DoesNotContain(program.Buffers, b => b.Kind == BufferKind.Weight && b.Name.Contains("-f16", StringComparison.Ordinal));
    }

    private static KernelProgram Lower(int rows, int k, int n, MatrixPrecision precision, bool matrixF16)
    {
        var tg = new TG();
        var x = tg.InF("x", rows, k);
        var w = tg.RandW("w", DataType.F32, 0.03f, n, k);
        var y = tg.B.MatMul(x, w);
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps };
        if (matrixF16)
        {
            features.Add(DeviceFeatures.MatrixF16);
        }

        return GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = features,
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            Compile = new CompileOptions { MaxTokens = rows, MatrixPrecision = precision },
        });
    }
}
