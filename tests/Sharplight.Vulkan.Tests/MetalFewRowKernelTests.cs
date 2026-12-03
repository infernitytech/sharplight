using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The kernels plain Metal steps of 3-8 rows select for a Q4_0 / Q4_K matmul (#904, #949): Q4_0's 3-row steps take the single-row layout's
/// 4-column bucket (<c>matvec_sk</c>), its 4-8-row steps the few-row MMA kernel (<c>matvec_mma</c>, per-block form since #949), and Q4_K's 3-8
/// rows the MMA kernel. Lowers for Metal without a device.
/// </summary>
public sealed class MetalFewRowKernelTests
{
    [Theory]
    [InlineData("q4_0", 3)]
    [InlineData("q4_k", 2)]
    public void FewRowStepsSelect(string format, int lastBucketRows)
    {
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.MetalPlainMatvecRows is not null || Sharplight.Shaders.DiagnosticSwitches.FewRowMmaMinRows is not null
            || Sharplight.Shaders.DiagnosticSwitches.RowInvariantRows is not null, "the toggles force the rows");
        const int N = 2048;
        const int K = 3840;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var y = tg.B.MatMul(x, tg.RandW("w", DataType.Get(format), 0.1f, N, K));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
            {
                Target = ShaderTarget.Metal,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16Small, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
                MaxSharedMemory = 32768,
                ComputeUnits = 12,
                Compile = new CompileOptions { MaxTokens = 8 },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        for (int rows = 3; rows <= 8; rows++)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            var entries = program.Launches.Select(l => l.Select(b)?.Kernel.EntryPoint).Where(e => e is "matvec_sk" or "matvec_mma").ToList();
            Assert.Equal([rows <= lastBucketRows ? "matvec_sk" : "matvec_mma"], entries);
        }
    }
}
