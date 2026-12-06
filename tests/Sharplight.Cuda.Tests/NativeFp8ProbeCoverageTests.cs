using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #1848 (#1321 finding): the hand-written FP8 GEMM compiles only the tile heights and stream-K walk its probe rows select
/// (<c>NativeFp8Variants</c>, <c>NativeFp8StreamKUsed</c>), so a batch whose choice no probe saw has no launch and leaves its output
/// unwritten. Every row count of a launch's range must select a compiled (tile, stream-K) pair — checked here row by row for Qwen3-like
/// FP8 shapes on Ada (no tensor copies) and Blackwell (tensor copies, stream-K) SM counts. No device or NVRTC needed: only the estimates run.
/// </summary>
public sealed class NativeFp8ProbeCoverageTests
{
    public static TheoryData<int, int> Devices => new()
    {
        { 89, 128 },
        { 89, 76 },
        { 120, 188 },
        { 120, 170 },
        { 120, 82 },
    };

    [Theory]
    [MemberData(nameof(Devices))]
    public void EveryBatchSelectsACompiledTile(int computeCapability, int sms)
    {
        var tg = new TG();
        var x = tg.InF("x", 4, 64);
        tg.B.Output("y", x);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [x], DeviceSlot = 0 };
        var compiler = new SlangCompiler(new NvrtcTranslator(computeCapability));
        var options = new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = sms,
            Compile = new CompileOptions { MaxTokens = 8192, MatrixPrecision = MatrixPrecision.Fast },
        };

        // [K → N]: Qwen3-8B / 14B / 32B / 3.8-27B projections (q / k / v, o, gate / up, down) and a few narrow ones.
        (long N, long K)[] shapes =
        [
            (4096, 4096), (1024, 4096), (512, 4096), (6144, 4096), (12288, 4096), (4096, 12288), (5120, 5120), (17408, 5120), (5120, 17408),
            (768, 3072), (3072, 768), (8192, 1024), (1024, 8192), (25600, 5120), (5120, 25600), (2048, 2048),
        ];
        // The launches' row ranges: decode form + prompt tiles from 1, the residual / prompt launches from 65, and odd bounds.
        (long Min, long Max, bool Decode)[] ranges = [(1, 2048, true), (65, 2048, false), (65, 8192, false), (17, 1000, true), (100, 777, false), (128, 129, false)];
        var failures = new List<string>();
        foreach (var (n, k) in shapes)
        {
            foreach (var (min, max, decode) in ranges)
            {
                foreach (bool dual in new[] { false, true })
                {
                    var unserved = GraphLowerer.UnservedFp8Rows(segment, compiler, options, n, k, min, max, dual, decode);
                    if (unserved.Count > 0)
                    {
                        failures.Add($"[{k}→{n}] rows {min}-{max} dual={dual}: {string.Join(", ", unserved.Take(8))}");
                    }
                }
            }
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }
}
