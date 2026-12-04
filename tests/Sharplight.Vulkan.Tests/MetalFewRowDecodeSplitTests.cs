using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The key ranges of Metal's few-row decode attention form (#1405): with the GPU's core count known, a row's ranges fill one wave of
/// resident workgroups (8 per core: Qwen2.5-0.5B's 14 heads, one per workgroup, on 12 cores split a single row into 6 ranges, two rows
/// into 3, four into 1), without it the configured 1024-workgroup target (64 ranges at most). Lowers for Metal without a device: the
/// decode launch's grid z is the split count.
/// </summary>
public sealed class MetalFewRowDecodeSplitTests
{
    [Theory]
    [InlineData(12, 1, 6)]
    [InlineData(12, 2, 3)]
    [InlineData(12, 4, 1)]
    [InlineData(0, 1, 64)]
    [InlineData(0, 4, 18)]
    [InlineData(0, 2, 36)]
    public void FewRowRangesFillOneWave(int gpuCores, int rows, int splits)
    {
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeConfigSet || Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeHeadsPerGroup is not null
            || !Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeFewRows || Sharplight.Shaders.DiagnosticSwitches.RowInvariantRows is not null,
            "the toggles change the decode form");
        const int D = 64, Hq = 14, Hkv = 2;
        var tg = new TG("metal-few-row-decode");
        var qi = tg.InF("q", TG.T, Hq, D);
        var ki = tg.InF("k", TG.T, Hkv, D);
        var vi = tg.InF("v", TG.T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var o = tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(D));
        tg.B.Output("o", o);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [qi, ki, vi], Outputs = [o], DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
            {
                Target = ShaderTarget.Metal,
                SubgroupSize = 32,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16Small, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
                MaxSharedMemory = 32768,
                GpuCores = gpuCores,
                CrossWorkgroupFences = false,
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 16384 },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
        var decode = Assert.Single(program.Launches.Select(l => l.Select(b)), v => v?.Kernel.EntryPoint == "decode");
        var grid = decode!.Grid(b);
        Assert.Equal((uint)rows, grid.Y);
        Assert.Equal((uint)splits, grid.Z);
    }
}
