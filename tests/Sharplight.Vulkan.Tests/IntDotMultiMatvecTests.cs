using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Projections sharing x (q / k / v) whose single rows take the integer-dot matvec run as one multi-output launch (mmvq.slang
/// <c>mmvq_multi</c>, #470) on SPIR-V: at one row and in the row-invariant 2-row bucket, not where Q8_0 single rows stay on the f32 matvec
/// (<see cref="CompileOptions.ExactSingleRowActivations"/>), nor on CUDA C++ (no explicit chunk sums there). Lowers without a device; the
/// bit-identity of the merged members with their own launches is <see cref="RowInvarianceTests.SharedInputMatMul"/>'s.
/// </summary>
public sealed class IntDotMultiMatvecTests
{
    [Theory]
    [InlineData("q8_0", 4096, null, 0, true)]
    [InlineData("q8_0", 4096, null, 4, true)]
    [InlineData("q8_0", 5120, true, 0, false)]
    [InlineData("q4_k", 4096, null, 0, true)]
    [InlineData("q4_k", 4096, null, 4, true)]
    [InlineData("q6_k", 5120, null, 0, true)]
    public void QkvSingleRowsRunOneLaunch(string fmt, int k, bool? exactSingleRows, int invariantRows, bool merged)
    {
        Assert.SkipWhen(!Sharplight.Shaders.DiagnosticSwitches.MultiMatvec || !Sharplight.Shaders.DiagnosticSwitches.IntDotMultiMatvec || Sharplight.Shaders.DiagnosticSwitches.MultiMatvecMaxRows is not null
            || Sharplight.Shaders.DiagnosticSwitches.RowInvariantRows is not null, "the toggles change the merged launches");
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        int[] widths = [k, 1024, 1024];
        var outputs = new List<Value>();
        for (int i = 0; i < widths.Length; i++)
        {
            var y = tg.B.MatMul(x, tg.RandW($"w{i}", DataType.Get(fmt), 0.03f, widths[i], k));
            tg.B.Output($"y{i}", y);
            outputs.Add(y);
        }

        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [.. outputs], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Target = ShaderTarget.SpirV,
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            Compile = new CompileOptions { MaxTokens = 8, ExactSingleRowActivations = exactSingleRows, RowInvariantRows = invariantRows },
        });

        for (int rows = 1; rows <= 4; rows++)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows, [WellKnown.RowInvariantStepSymbol] = invariantRows > 0 ? 1 : 0 });
            var names = program.Launches.Where(l => l.Name.StartsWith("matmul", StringComparison.Ordinal) && !l.Name.Contains("x→", StringComparison.Ordinal)
                && l.Select(b) is not null).Select(l => l.Name).ToList();
            bool expectMerged = merged && (rows == 1 || (rows == 2 && invariantRows > 0));
            var multi = names.Where(n => n.StartsWith("matmul multi", StringComparison.Ordinal) && n.EndsWith("int-dot", StringComparison.Ordinal)).ToList();
            Assert.True(expectMerged ? multi.Count == 1 && names.Count == 1 : multi.Count == 0, $"{rows} rows: {string.Join(", ", names)}");
        }
    }
}
