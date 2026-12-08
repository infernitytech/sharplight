using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #1742: launch variants for row counts no batch can have are not compiled. A ViT-like product over [N, 197, 768] (dynamic N up to 8,
/// flattened to 197·N rows) only sees multiples of 197: its lowering keeps no matvec, int-dot matvec or skinny GEMM launch (on Ada, where
/// the int8 GEMM serves Q8_0 from 33 rows, no gemm_cm2 either), and every variant it keeps is the one selected for some batch. An LLM-like product over T
/// tokens (every row count from 1) keeps the small-batch launches. Lowered for CUDA through NVRTC without a device.
/// </summary>
public sealed class ReachableRowVariantsCodeTests
{
    private const int Hidden = 768;

    [Theory]
    [InlineData(89, 1)]
    [InlineData(89, 8)]
    [InlineData(120, 8)]
    public void EncoderRowsCompileOnlyTheVariantsTheirBatchesSelect(int computeCapability, int maxBatch)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.FlattenSymbolicMatMulRows, "SHARPLIGHT_FLATTEN_SYMBOLIC_MATMUL_ROWS is off");
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.MmqMinRows is not null || Sharplight.Shaders.DiagnosticSwitches.NativeMmqMinRows is not null, "an int8 GEMM row switch is set");
        var tg = new TG();
        var x = tg.InF("x", Dim.Sym("N"), 197, Hidden);
        var y = tg.B.MatMul(x, tg.RandW("w", DataType.Q8_0, 0.05f, 3 * Hidden, Hidden));
        tg.B.Output("y", y);
        var program = Lower(tg, x, y, computeCapability, new Dictionary<string, long> { ["N"] = maxBatch });

        var entries = program.Launches.SelectMany(l => l.Variants).Select(v => v.Kernel.EntryPoint).ToList();
        string all = string.Join(", ", entries);
        Assert.False(entries.Any(new[] { "matvec", "matvec_sk", "mmvq", "gemm_sk" }.Contains), all);
        if (computeCapability == 89)
        {
            // GeForce Ada: Q8_0 products take the int8 MMA GEMM from 33 rows, so every batch runs it and nothing else.
            Assert.True(entries.Contains("gemm_mmq_native") && !entries.Contains("gemm_cm2") && !entries.Contains("gemm_mmq"), all);
        }

        var bindings = Enumerable.Range(1, maxBatch).Select(n => new Bindings(new Dictionary<string, long> { ["N"] = n })).ToArray();
        foreach (var launch in program.Launches)
        {
            foreach (var variant in launch.Variants)
            {
                Assert.True(bindings.Any(b => ReferenceEquals(launch.Select(b), variant)),
                    $"{launch.Name}: {variant.Kernel.EntryPoint} is selected for no batch of 1-{maxBatch}");
            }
        }
    }

    [Theory]
    [InlineData(89)]
    [InlineData(120)]
    public void TokenRowsKeepTheSmallBatchLaunches(int computeCapability)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var tg = new TG();
        var x = tg.InF("x", TG.T, Hidden);
        var y = tg.B.MatMul(x, tg.RandW("w", DataType.Q8_0, 0.05f, 3 * Hidden, Hidden));
        tg.B.Output("y", y);
        var program = Lower(tg, x, y, computeCapability, new Dictionary<string, long>());

        var entries = program.Launches.SelectMany(l => l.Variants).Select(v => v.Kernel.EntryPoint).ToHashSet();
        string all = string.Join(", ", entries);
        Assert.True(computeCapability != 89 || entries.Contains("gemm_mmq_native"), all);
        // Single rows and decode batches (matvecs / int-dot matvecs), and the batches between them and the int8 GEMM.
        Assert.True(entries.Overlaps(["matvec", "matvec_sk", "mmvq"]), all);
        Assert.True(entries.Overlaps(["gemm_sk", "gemm_cm2"]), all);
    }

    private static KernelProgram Lower(TG tg, Value x, Value y, int computeCapability, Dictionary<string, long> bounds)
    {
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        return GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 512, ContextLength = 512, SymbolBounds = bounds },
        });
    }
}
