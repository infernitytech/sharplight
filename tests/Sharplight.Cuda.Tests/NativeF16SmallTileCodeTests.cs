using System.Text;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;
using Switches = Sharplight.Shaders.DiagnosticSwitches;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The 64 x 128 prompt tile of the hand-written f16 GEMM (<c>gemm_f16_native.cu</c> H_CFG 4, #2887): with tensor copies (sm_120, 188 SMs) the
/// estimate gives it the narrow and short products whose larger tiles fill few SMs (Qwen4-35B-A3B's [2048 → 512] and [2048 → 256] at 1,000
/// rows), not the wide ones ([2048 → 8192] at 2,048 rows); without tensor copies (sm_89) it never serves. The tile shows in the launch's
/// tensor maps: activation boxes of 64 rows, weight boxes of 128.
/// </summary>
public sealed class NativeF16SmallTileCodeTests
{
    [Theory]
    [InlineData(120, 2048, 512, 1000, true)]
    [InlineData(120, 2048, 256, 1000, true)]
    [InlineData(120, 2048, 8192, 2048, false)]
    [InlineData(89, 2048, 512, 1000, false)]
    public void NarrowProductsTakeTheSmallTile(int computeCapability, int k, int n, int rows, bool small)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Switches.NativeF16SmallTile && Switches.NativeF16Config is null && Switches.NativeF16Speed4 is null
            && Switches.LibraryGemmMinRows is null && Switches.NativeF16Tma, "a #2887 switch is set");
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var y = tg.B.MatMul(x, tg.RandW("w", DataType.F16, 0.02f, n, k));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = new CompileOptions { MaxTokens = 2048, MatrixPrecision = MatrixPrecision.Fast },
        });
        var bindings = new Bindings(new Dictionary<string, long> { ["T"] = rows });
        var running = program.Launches.SelectMany(l => l.Variants.Where(v => v.When(bindings)).Select(v => (l.Name, v.Kernel))).ToList();
        var gemm = Assert.Single(running, r => r.Kernel.EntryPoint == "gemm_f16_native");
        string code = Encoding.UTF8.GetString(gemm.Kernel.Code);
        int header = code.IndexOf(SlangCompiler.CudaTensorMapsHeader, StringComparison.Ordinal);
        string maps = header < 0 ? "" : code[(header + SlangCompiler.CudaTensorMapsHeader.Length)..].Split('\n')[0];
        bool smallTile = maps.Contains($"0 2 {2 * k},2048 {2 * k} 128,64;", StringComparison.Ordinal)
                         && maps.Contains($"1 2 {2 * k},{n} {2 * k} 128,128", StringComparison.Ordinal);
        Assert.True(smallTile == small, $"{gemm.Name}: tensor maps '{maps}'");
    }
}
