using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The query blocks of causal prefill on <c>fe</c>'s register softmax over an f32 KV cache on CUDA (#1713, fast matrix precision):
/// 64-query blocks with 32-key tiles, as bidirectional attention (#1693), instead of 128 x 64 (Vulkan keeps those for f32 caches:
/// Vulkan.Tests' <c>CausalFlashTilesTests</c>). The causal key ranges (<c>FE_KCHUNK</c>) split per block, so the combine follows. Lowered
/// through NVRTC without a device.
/// </summary>
public sealed class CausalFlashTilesCodeTests
{
    /// <summary>A 2,048-row prompt step over a 32K f32 cache: <c>fe</c>, then the key ranges' <c>combine</c>; one block per 64 rows.</summary>
    [Theory]
    [InlineData(128)]
    [InlineData(64)]
    public void F32CachePromptTakes64QueryBlocks(int d)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionCausalFlash && Sharplight.Shaders.DiagnosticSwitches.AttentionRegisterSoftmax
            && Sharplight.Shaders.DiagnosticSwitches.AttentionCausalTiles && Sharplight.Shaders.DiagnosticSwitches.AttentionRegisterSoftmaxRows == 128
            && Sharplight.Shaders.DiagnosticSwitches.AttentionCausalKeyChunk > 0 && Sharplight.Shaders.DiagnosticSwitches.AttentionExtraMacros.Count == 0,
            "attention toggles change the kernel choice");
        const int hq = 8;
        const int hkv = 2;
        var tg = new TG();
        var qi = tg.InF("q", TG.T, hq, d);
        var ki = tg.InF("k", TG.T, hkv, d);
        var vi = tg.InF("v", TG.T, hkv, d);
        var kc = tg.State("kc", DataType.F32, StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
        var vc = tg.State("vc", DataType.F32, StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var o = tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(d));
        tg.B.Output("o", o);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [qi, ki, vi], Outputs = [o], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(89)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(89)),
            MaxSharedMemory = 101376,
            ComputeUnits = 128,
            Compile = new CompileOptions { MaxTokens = 2048, ContextLength = 32768, MatrixPrecision = MatrixPrecision.Fast },
        });

        var b = new Bindings(new Dictionary<string, long> { ["T"] = 2048 });
        var launches = program.Launches.Where(l => l.Name.StartsWith("attention", StringComparison.Ordinal) && l.Select(b) is not null).Select(l => l.Select(b)!).ToList();
        Assert.True(launches.Select(l => l.Kernel.EntryPoint).SequenceEqual(["fe", "combine"]), string.Join(", ", launches.Select(l => l.Kernel.EntryPoint)));
        var grid = launches[0].Grid(b);
        Assert.Equal(((uint)hq, 2048u / 64), (grid.X, grid.Y));
    }
}
