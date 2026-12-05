using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The query blocks of causal prefill on <c>fe</c>'s register softmax (#1713): f16 caches take 64-query blocks with 32-key tiles (as
/// bidirectional attention, #1693), f32 caches keep 128 x 64 on Vulkan (CUDA: <c>CausalFlashTilesCodeTests</c>). The causal key ranges
/// (<c>FE_KCHUNK</c>) split per block, so the combine follows. Lowers for an NVIDIA-like Vulkan device without a device.
/// </summary>
public sealed class CausalFlashTilesTests
{
    /// <summary>A 2,048-row prompt step over a 32K cache: <c>fe</c>'s grid has one block per <paramref name="blockRows"/> rows.</summary>
    [Theory]
    [InlineData("f16", 128, 64)]
    [InlineData("f16", 64, 64)]
    [InlineData("f32", 128, 128)]
    [InlineData("f32", 64, 128)]
    public void PromptBlocksFollowTheCacheType(string cacheType, int d, int blockRows)
    {
        SkipUnlessDefaults();
        var program = Lower(cacheType, d, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            SubgroupSize = 32,
            Compile = new CompileOptions { MaxTokens = 2048, ContextLength = 32768, MatrixPrecision = MatrixPrecision.Fast },
        });
        AssertPromptBlocks(program, blockRows);
    }

    /// <summary>Skips when a toggle changes the kernel choice of causal prefill.</summary>
    private static void SkipUnlessDefaults()
        => Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionCausalFlash && Sharplight.Shaders.DiagnosticSwitches.AttentionRegisterSoftmax
            && Sharplight.Shaders.DiagnosticSwitches.AttentionCausalTiles && Sharplight.Shaders.DiagnosticSwitches.AttentionRegisterSoftmaxRows == 128
            && Sharplight.Shaders.DiagnosticSwitches.AttentionCausalKeyChunk > 0 && Sharplight.Shaders.DiagnosticSwitches.AttentionExtraMacros.Count == 0
            && !Sharplight.Shaders.DiagnosticSwitches.AttentionWorkgroupMatrix, "attention toggles change the kernel choice");

    /// <summary>Lowers a causal attention of 8 query heads over a <paramref name="cacheType"/> cache of 2 KV heads (head size <paramref name="d"/>).</summary>
    private static KernelProgram Lower(string cacheType, int d, SlangCompiler compiler, LoweringOptions options)
    {
        const int hq = 8;
        const int hkv = 2;
        var tg = new TG();
        var qi = tg.InF("q", TG.T, hq, d);
        var ki = tg.InF("k", TG.T, hkv, d);
        var vi = tg.InF("v", TG.T, hkv, d);
        var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
        var vc = tg.State("vc", DataType.Get(cacheType), StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var o = tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(d));
        tg.B.Output("o", o);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [qi, ki, vi], Outputs = [o], DeviceSlot = 0 };
        return GraphLowerer.Lower(segment, compiler, options);
    }

    /// <summary>Asserts a 2,048-row step's launches (<c>fe</c>, then the key ranges' <c>combine</c>) and <c>fe</c>'s grid (8 heads, blocks).</summary>
    private static void AssertPromptBlocks(KernelProgram program, int blockRows)
    {
        var b = new Bindings(new Dictionary<string, long> { ["T"] = 2048 });
        var launches = program.Launches.Where(l => l.Name.StartsWith("attention", StringComparison.Ordinal) && l.Select(b) is not null).Select(l => l.Select(b)!).ToList();
        Assert.True(launches.Select(l => l.Kernel.EntryPoint).SequenceEqual(["fe", "combine"]), string.Join(", ", launches.Select(l => l.Kernel.EntryPoint)));
        var grid = launches[0].Grid(b);
        Assert.Equal((8u, (uint)(2048 / blockRows)), (grid.X, grid.Y));
    }
}
