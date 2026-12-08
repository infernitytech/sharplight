using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The single-row dual gate / up int-dot matvec writes the q8_1 row of its product for the down projection's int-dot matvec (mmvq.slang
/// <c>MQ_Y8</c>, #1173): at one row the down projection runs without its own quantize_q8_1 launch, at more rows it quantizes; not where
/// workgroups cannot hand data to each other. Lowers without a device; the bytes equal quantize_q8_1's
/// (<see cref="RowInvarianceTests.GateUpDownMatMul"/>).
/// </summary>
public sealed class IntDotQ8CopyTests
{
    [Theory]
    [InlineData("q8_0", true)]
    [InlineData("q4_k", true)]
    [InlineData("q6_k", true)]
    [InlineData("q4_k", false)]
    public void SingleRowsSkipTheDownProjectionsQuantize(string fmt, bool fences)
    {
        Assert.SkipWhen(!Sharplight.Shaders.DiagnosticSwitches.IntDotQ8Copy, "SHARPLIGHT_MMVQ_Y8=0");
        const int K = 1024, N = 4096;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.03f, N, K));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.03f, N, K));
        var y = tg.B.MatMul(tg.B.Mul(tg.B.Silu(g), u), tg.RandW("wd", DataType.Get(fmt), 0.03f, K, N));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Target = ShaderTarget.SpirV,
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            CrossWorkgroupFences = fences,
            Compile = new CompileOptions { MaxTokens = 8, ExactSingleRowActivations = false },
        });

        for (int rows = 1; rows <= 2; rows++)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows, [WellKnown.RowInvariantStepSymbol] = 0 });
            var names = program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name).ToList();
            int quantizes = names.Count(n => n.EndsWith("x→q8", StringComparison.Ordinal));
            Assert.True(quantizes == (rows == 1 && fences ? 1 : 2), $"{rows} rows: {string.Join(", ", names)}");
        }
    }
}
