using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The kernel Vulkan prompt rows select for causal attention over quantized caches (#1325): q8_0 and f8e4m3_b32 rows run the
/// register-softmax flash kernel <c>fe</c> at head sizes 256 and 512 (Gemma 4's window and global layers). Before #1325 f8e4m3_b32
/// caches at 512 had only the per-(head, query) kernel <c>main</c>, whose time grows with queries x keys: unsloth/gemma-4-E4B-it-NVFP4
/// prefill fell from 13.4K tok/s at 512 tokens to 944 at 32K. Lowers for an NVIDIA-like Vulkan device without a device.
/// </summary>
public sealed class QuantizedKvFlashPrefillTests
{
    [Theory]
    [InlineData("f8e4m3_b32", 512, 8, 2)]
    [InlineData("f8e4m3_b32", 256, 8, 2)]
    [InlineData("f8e4m3", 512, 8, 2)]   // per-tensor FP8 rows (#1956) read as scale-less 32-value blocks
    [InlineData("f8e4m3", 256, 8, 2)]
    [InlineData("q8_0", 512, 8, 2)]
    [InlineData("f16", 512, 8, 2)]
    public void PromptRowsTakeTheFlashKernel(string cacheType, int D, int Hq, int Hkv)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionFeQ8 && Sharplight.Shaders.DiagnosticSwitches.AttentionCausalFlash
            && Sharplight.Shaders.DiagnosticSwitches.AttentionRegisterSoftmax && Sharplight.Shaders.DiagnosticSwitches.AttentionWideRegisterSoftmax
            && !Sharplight.Shaders.DiagnosticSwitches.AttentionWorkgroupMatrix, "attention toggles change the kernel choice");
        var tg = new TG();
        var qi = tg.InF("q", TG.T, Hq, D);
        var ki = tg.InF("k", TG.T, Hkv, D);
        var vi = tg.InF("v", TG.T, Hkv, D);
        var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.Get(cacheType), StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var o = tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(D));
        tg.B.Output("o", o);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [qi, ki, vi], Outputs = [o], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            SubgroupSize = 32,
            Compile = new CompileOptions { MaxTokens = 2048, ContextLength = 32768 },
        });

        foreach (int rows in new[] { 64, 700, 2048 })
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            var entries = program.Launches.Where(l => l.Name.StartsWith("attention", StringComparison.Ordinal) && l.Select(b) is not null)
                .Select(l => l.Select(b)!.Kernel.EntryPoint).ToList();
            // Up to head size 256 the prompt rows' key ranges of a long cache are merged by the combine (#1332; Gemma 4's 512 keeps one
            // workgroup per block).
            string[] expected = D <= 256 && Sharplight.Shaders.DiagnosticSwitches.AttentionCausalKeyChunk > 0 ? ["fe", "combine"] : ["fe"];
            Assert.True(entries.SequenceEqual(expected), $"{cacheType} D={D}, {rows} rows: {string.Join(", ", entries)}");
        }
    }
}
