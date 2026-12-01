using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Which products of two activations the split-f16 GEMM takes (#464, #531): at least 2^27 multiply-adds, and on devices with many
/// compute units under strict precision no long K over few output tiles (the SIMT bmm splits K there), on up to 128 units no long K
/// over at most 64 columns and 8192+ rows (#637). Lowers without a device.
/// </summary>
public sealed class SplitHalfBmmGateTests
{
    [Theory]
    [InlineData(1024, 128, 1024, 188, MatrixPrecision.Strict, true)]
    [InlineData(1024, 64, 1024, 188, MatrixPrecision.Strict, false)]
    [InlineData(1024, 64, 1024, 188, MatrixPrecision.Fast, false)]
    [InlineData(1024, 384, 512, 188, MatrixPrecision.Strict, true)]
    [InlineData(512, 512, 1024, 188, MatrixPrecision.Strict, false)]
    [InlineData(512, 512, 1024, 188, MatrixPrecision.Fast, true)]
    [InlineData(1024, 512, 1024, 188, MatrixPrecision.Strict, true)]
    [InlineData(4096, 512, 64, 188, MatrixPrecision.Strict, false)]
    [InlineData(4096, 512, 64, 82, MatrixPrecision.Strict, true)]
    [InlineData(4096, 512, 64, 0, MatrixPrecision.Strict, true)]
    [InlineData(512, 512, 1024, 82, MatrixPrecision.Strict, true)]
    [InlineData(8192, 512, 64, 82, MatrixPrecision.Strict, false)]
    [InlineData(8192, 512, 64, 82, MatrixPrecision.Fast, true)]
    [InlineData(16384, 512, 64, 82, MatrixPrecision.Strict, false)]
    [InlineData(16384, 512, 64, 188, MatrixPrecision.Strict, true)]
    [InlineData(8192, 256, 64, 82, MatrixPrecision.Strict, true)]
    [InlineData(8192, 512, 128, 82, MatrixPrecision.Strict, true)]
    [InlineData(64, 512, 8192, 82, MatrixPrecision.Strict, true)]
    [InlineData(8192, 512, 64, 0, MatrixPrecision.Strict, true)]
    public void SplitHalfTakesTheBmm(int rows, int k, int columns, int units, MatrixPrecision precision, bool expected)
    {
        var tg = new TG();
        var a = tg.InF("a", rows, k);
        var b = tg.InF("b", k, columns);
        var y = tg.B.Emit1("BatchMatMul", [a, b]);
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [a, b], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = units,
            Compile = new CompileOptions { MaxTokens = 1, MatrixPrecision = precision },
        });

        string launches = string.Join("; ", program.Launches.Select(l => l.Name));
        Assert.True(launches.Contains("-f16", StringComparison.Ordinal) == expected, launches);
    }
}
