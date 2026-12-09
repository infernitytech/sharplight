using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.WebGpu.Tests;

/// <summary>
/// On WGSL the single-row int-dot matvec quantizes its activation row into shared memory itself (mmvq.slang <c>MQ_XS</c>, #2481): a decode
/// step launches no quantize_q8_1 for x that no norm wrote as q8_1 rows (the down projection's input, a plain input). Single rows of Q8_0
/// weights still stay on the f32 matvec by default (<c>ExactSingleRowActivations</c>; faster with wgpu's barriers). Steps of 2+ rows keep
/// the quantize launch.
/// Lowers without a device.
/// </summary>
public sealed class WgslIntDotSharedXTests
{
    [Theory]
    [InlineData("q8_0", false)]
    [InlineData("q4_k", null)]
    [InlineData("q8_0", null)]
    public void SingleRowsQuantizeInTheMatvec(string fmt, bool? exactSingleRows)
    {
        Assert.SkipWhen(!DiagnosticSwitches.IntDotSharedX, "SHARPLIGHT_MMVQ_SHARED_X=0");
        const int K = 1024, N = 2048;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.03f, N, K));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.03f, N, K));
        var y = tg.B.MatMul(tg.B.Mul(tg.B.Silu(g), u), tg.RandW("wd", DataType.Get(fmt), 0.03f, K, N));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), WgslOptions(new CompileOptions { MaxTokens = 8, ExactSingleRowActivations = exactSingleRows }));

        for (int rows = 1; rows <= 2; rows++)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows, [WellKnown.RowInvariantStepSymbol] = 0 });
            var names = program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name).ToList();
            int quantizes = names.Count(n => n.EndsWith("x→q8", StringComparison.Ordinal));
            int intDot = names.Count(n => n.EndsWith("int-dot", StringComparison.Ordinal));
            string all = string.Join(", ", names);
            if (rows == 1 && fmt == "q8_0" && exactSingleRows != false)
            {
                // Q8_0 single rows on the f32 matvec: no int-dot launch at all.
                Assert.True(quantizes == 0 && intDot == 0, $"{rows} rows: {all}");
            }
            else
            {
                // Gate / up (one dual launch) and down: x and the down projection's input quantized by launches of their own from 2 rows on only.
                Assert.True(intDot == 2 && quantizes == (rows == 1 ? 0 : 2), $"{rows} rows: {all}");
            }
        }
    }

    /// <summary>
    /// Projections sharing x (q / k / v) keep the quantize_q8_1 launch and run their single rows as one multi-output int-dot launch on WGSL
    /// (mmvq.slang <c>mmvq_multi</c>, #2481) instead of a self-quantizing matvec each; not in compiles with row-invariant rows, where the
    /// merged launch would have to round as the members' own launches (SPIR-V's explicit chunk sums, which naga does not keep).
    /// </summary>
    [Theory]
    [InlineData("q8_0", 0, true)]
    [InlineData("q4_k", 0, true)]
    [InlineData("q8_0", 4, false)]
    public void QkvSingleRowsRunOneLaunch(string fmt, int invariantRows, bool merged)
    {
        Assert.SkipWhen(!DiagnosticSwitches.MultiMatvec || !DiagnosticSwitches.IntDotMultiMatvec || DiagnosticSwitches.MultiMatvecMaxRows is not null
            || DiagnosticSwitches.RowInvariantRows is not null, "the toggles change the merged launches");
        const int K = 1024;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        int[] widths = [2048, 512, 512];
        var outputs = new List<Value>();
        for (int i = 0; i < widths.Length; i++)
        {
            var y = tg.B.MatMul(x, tg.RandW($"w{i}", DataType.Get(fmt), 0.03f, widths[i], K));
            tg.B.Output($"y{i}", y);
            outputs.Add(y);
        }

        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [.. outputs], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), WgslOptions(new CompileOptions { MaxTokens = 8, ExactSingleRowActivations = false, RowInvariantRows = invariantRows }));
        var b = new Bindings(new Dictionary<string, long> { ["T"] = 1, [WellKnown.RowInvariantStepSymbol] = 0 });
        var names = program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name).ToList();
        var multi = names.Where(n => n.StartsWith("matmul multi", StringComparison.Ordinal) && n.EndsWith("int-dot", StringComparison.Ordinal)).ToList();
        // x is a graph input here, outside the arena: every member quantizes it for itself (as on SPIR-V); norm outputs share one copy.
        var products = names.Where(n => !n.EndsWith("x→q8", StringComparison.Ordinal)).ToList();
        Assert.True(merged ? multi.Count == 1 && products.Count == 1 : multi.Count == 0, string.Join(", ", names));
    }

    private static LoweringOptions WgslOptions(CompileOptions compile) => new()
    {
        Target = ShaderTarget.Wgsl,
        Features = new HashSet<string> { DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
        SubgroupSize = 32,
        MaxSharedMemory = 32768,
        CrossWorkgroupFences = false,
        OrdersEveryDispatch = true,
        Compile = compile,
    };
}
