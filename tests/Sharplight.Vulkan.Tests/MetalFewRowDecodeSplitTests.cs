using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The key ranges of Metal's few-row decode attention form (#1405): with the GPU's core count known, a row's ranges fill one wave of
/// resident workgroups (8 per core: Qwen2.5-0.5B's 14 heads, one per workgroup, on 12 cores split a single row into 6 ranges, two rows
/// into 3, four into 1), without it the configured 1024-workgroup target (64 ranges at most). The single form of models without a few-row
/// form (#1478) fills a wave of 4 workgroups per core while its rows fit in it; at head size 64 its single rows take 2 per core (#2541). Lowers for Metal without a device: the decode launch's grid z is the split count.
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
        => AssertSplits(gpuCores, rows, splits, 14, 2, 64);

    /// <summary>
    /// The single decode form (GQA groups of 2, both heads in one workgroup: one workgroup per KV head and key range; Qwen3-0.6B has 8 KV
    /// heads): 4 workgroups per core while the rows fit in that wave, so 12 cores split one row of 8 KV heads into 6 ranges, two rows into 3,
    /// four into 1, while four rows of 16 KV heads (64 workgroups per range) take the configured 1024 target (16 ranges); without the core
    /// count 1024 workgroups (64 ranges at most).
    /// </summary>
    [Theory]
    [InlineData(12, 1, 8, 6)]
    [InlineData(12, 2, 8, 3)]
    [InlineData(12, 4, 8, 1)]
    [InlineData(12, 4, 16, 16)]
    [InlineData(0, 1, 8, 64)]
    [InlineData(0, 4, 8, 32)]
    public void SingleFormRangesFillOneWave(int gpuCores, int rows, int kvHeads, int splits)
        => AssertSplits(gpuCores, rows, splits, 2 * kvHeads, kvHeads, 128);

    /// <summary>
    /// The single form at head size 64 (#2541; SmolLM2-135M: 9 heads on 3 KV heads, a group's 3 heads in one workgroup, so 3 workgroups per
    /// key range): a single row aims for 2 workgroups per core (8 ranges on 12 cores; the kernel takes 4 of them once each holds 1,024 keys,
    /// which the grid does not show), while two and four rows keep the wave of 4 per core (8 and 4 ranges per row). Without the core count 1024 workgroups (64 ranges at most).
    /// </summary>
    [Theory]
    [InlineData(12, 1, 8)]
    [InlineData(12, 2, 8)]
    [InlineData(12, 4, 4)]
    [InlineData(0, 1, 64)]
    public void SingleRowsOfSmallHeadsTakeHalfTheWave(int gpuCores, int rows, int splits)
        => AssertSplits(gpuCores, rows, splits, 9, 3, 64);

    /// <summary>
    /// The single form where several workgroups share a KV head (#1556): Gemma 4-style global heads (8 query heads per KV head of size 512)
    /// take 2 heads per workgroup in 32 KiB of shared memory, so 4 workgroups read the same keys. Those launches aim at the wave at every row
    /// count: with 4 KV heads (16 workgroups per range) one row takes 3 ranges, four rows (64 workgroups, beyond the wave) one range per row
    /// where the plain single form takes the configured 1024 target (16 ranges, as without the core count).
    /// </summary>
    [Theory]
    [InlineData(12, 1, 3)]
    [InlineData(12, 2, 1)]
    [InlineData(12, 4, 1)]
    [InlineData(0, 4, 16)]
    public void SharedKvHeadRangesStayInOneWave(int gpuCores, int rows, int splits)
        => AssertSplits(gpuCores, rows, splits, 32, 4, 512);

    private static void AssertSplits(int gpuCores, int rows, int splits, int hq, int hkv, int d)
    {
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeConfigSet || Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeHeadsPerGroup is not null
            || !Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeFewRows || Sharplight.Shaders.DiagnosticSwitches.RowInvariantRows is not null
            || Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeWavePerCore is not null || Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeFewWavePerCore is not null
            || Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeRowWave is not null,
            "the toggles change the decode form");
        var tg = new TG("metal-few-row-decode");
        var qi = tg.InF("q", TG.T, hq, d);
        var ki = tg.InF("k", TG.T, hkv, d);
        var vi = tg.InF("v", TG.T, hkv, d);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var o = tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(d));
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
