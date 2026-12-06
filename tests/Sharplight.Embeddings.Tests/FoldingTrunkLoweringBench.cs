using System.Diagnostics;
using Sharplight.Architectures;
using Sharplight.Bio;
using Sharplight.Cuda;
using Sharplight.Runtime;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Host time of compiling ESMFold's 48-block trunk pass (#1952; FoldingTrunkGraph with its recycling and heads, #1920) at real sizes (C_s 1024, C_z 128, head widths 32) for an RTX 4090 profile,
/// without a GPU (NVRTC compiles the kernels; the first length also pays the JIT warm-up). Explicit: it compiles for tens of seconds.
/// Run: <c>dotnet run --project tests/Sharplight.Embeddings.Tests -c Release -- -method "*FoldingTrunkLoweringBench*" -explicit only</c>.
/// </summary>
public class FoldingTrunkLoweringBench
{
    [Fact(Explicit = true)]
    public async Task CompilesTheRealTrunk()
    {
        int blocks = FeatureToggles.ReadInt("SHARPLIGHT_BENCH_TRUNK_BLOCKS") ?? 48;
        var lengths = (FeatureToggles.Read("SHARPLIGHT_BENCH_TRUNK_LENGTHS") ?? "256,512,256,512").Split(',').Select(int.Parse).ToArray();
        // esmfold_v1: C_s 1024, C_z 128, the structure module's 384 / 128 channels, 12 IPA heads, 32 position bins.
        var config = new EsmFoldConfig { Blocks = blocks, SequenceHeadWidth = 32, PairwiseHeadWidth = 32, PositionBins = 32 };
        var weights = FoldingTrunkGraphTests.Weights(new Random(1952), blocks, cs: 1024, cz: 128, inner: 64, config, structureS: 384, structureZ: 128,
            ipaHeads: 12, shared: true);
        var provider = new CudaProvider();
        var output = TestContext.Current.TestOutputHelper;
        await provider.CompilePortableAsync(new PortableCompilationRequest(provider.CreateKnownProfile("rtx-4090"), (device, artifacts, cancellationToken) =>
        {
            foreach (int p in lengths)
            {
                var watch = Stopwatch.StartNew();
                var graph = FoldingTrunkGraph.Build(name => weights.GetValueOrDefault(name), p, blocks, config.SequenceHeadWidth, config.PairwiseHeadWidth);
                long build = watch.ElapsedMilliseconds;
                using var model = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions
                    {
                        MaxTokens = 1,
                        ContextLength = 1,
                        CacheFor = artifacts.For,
                        TimingLog = line => output?.WriteLine($"P={p}: {line}"),
                    },
                    DeviceReserveBytes = 0,
                });
                output?.WriteLine($"P={p}: build {build} ms, compile {watch.ElapsedMilliseconds - build} ms ({graph.Nodes.Count} nodes)");
            }
        }), TestContext.Current.CancellationToken);
    }
}
