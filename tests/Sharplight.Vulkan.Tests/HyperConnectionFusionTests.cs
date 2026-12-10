using Sharplight.Architectures;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Gated hyper-connections (<see cref="HyperConnections"/>, Qwen4 / Qwen3.8-Flash-Next) in few launches (#2771): the stream mix is one
/// elementwise chain over per-stream slices, the injection one Mul + Add in the [T, N, H] shape, and the next mixer's unweighted per-stream
/// norm is the head of its weight Mul, not the tail of the injection (which would store the normalized rows and read them back). Checked
/// against the CPU on the GPU and in the lowering.
/// </summary>
public sealed class HyperConnectionFusionTests
{
    private const int Streams = 4;
    private const int H = 256;
    private const int Rank = 32;

    private static void Mixer(TG tg, string prefix)
    {
        tg.RandW(prefix + "norm.weight", DataType.F32, 1f, Streams * H);
        tg.RandW(prefix + "down.weight", DataType.F16, 0.1f, Rank, Streams * H);
        tg.RandW(prefix + "up.weight", DataType.F16, 0.1f, Streams * H, Rank);
        tg.RandW(prefix + "inject.weight", DataType.BF16, 0.1f, Streams, Streams * H);
    }

    /// <summary>Two mixers as in a layer: mix, inject a block output, mix the new streams.</summary>
    private static (TG Tg, Value X, Value Y) BuildLayer()
    {
        var tg = new TG();
        var b = tg.B;
        Mixer(tg, "a.");
        Mixer(tg, "f.");
        var x = tg.InF("x", TG.T, Streams * H);
        var y = tg.InF("y", TG.T, H);
        var (mixed, inject) = HyperConnections.Mix(b, x, "a.", Streams, H, 1e-6f);
        var streams = HyperConnections.Inject(b, x, b.Add(y, mixed), inject!, Streams, H, "attn_residual");
        var (mixed2, _) = HyperConnections.Mix(b, streams, "f.", Streams, H, 1e-6f);
        b.Output("mixed", mixed);
        b.Output("streams", streams);
        b.Output("mixed2", mixed2);
        return (tg, x, y);
    }

    /// <summary>The mixers on the GPU against the CPU.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(40)]
    [InlineData(300)]
    public void MixersMatchTheCpu(int t)
    {
        Gpu.Require();
        var (tg, x, y) = BuildLayer();
        var step = new Step(t, 0, (x, Rnd.F((long)t * Streams * H, 7)), (y, Rnd.F((long)t * H, 8)));
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, [step], maxTokens: 512);
        var want = Diff.RunCpu(graph, [step], maxTokens: 512);
        for (int o = 0; o < want.Count; o++)
        {
            double scale = want[o].Max(v => Math.Abs((double)v));
            for (int i = 0; i < want[o].Length; i++)
            {
                Assert.True(float.IsFinite(got[o][i]) && Math.Abs(got[o][i] - want[o][i]) <= (0.01 * scale) + 1e-3,
                    $"T={t}: output {o}[{i}] {got[o][i]} vs {want[o][i]} (largest {scale})");
            }
        }
    }

    /// <summary>
    /// The lowering (NVRTC only, no device) of the injection followed by the next mixer's norm in the form the graph optimizer leaves (the
    /// reshapes between them folded): one <c>fused[Mul,Add]</c> launch for the injection and one <c>RmsNorm+fused[Mul]</c> for the norm and
    /// its per-stream weight — no <c>fused[Mul,Add]+RmsNorm</c> with a separate weight Mul after it.
    /// </summary>
    [Fact]
    public void InjectionLeavesTheNormToItsWeight()
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, Streams, H);
        var y = tg.InF("y", TG.T, 1, H);
        var inject = tg.InF("inject", TG.T, Streams, 1);
        var streams = b.Add(x, b.Mul(y, inject));
        var normalized = b.Mul(b.RmsNorm(streams, null, 1e-6f), b.Reshape(tg.RandW("w", DataType.F32, 1f, Streams * H), Streams, H));
        b.Output("streams", streams);
        b.Output("xn", normalized);
        var program = Lower(b.Build());
        if (program is null)
        {
            return;
        }

        var names = program.Launches.Where(l => l.Select(new Bindings(new Dictionary<string, long> { ["T"] = 2048 })) is not null).Select(l => l.Name).ToList();
        string all = string.Join("; ", names);
        Assert.True(names.Any(n => n.StartsWith("RmsNorm+fused[Mul]", StringComparison.Ordinal)), all);
        Assert.True(names.Any(n => n.StartsWith("fused[Mul,Add]", StringComparison.Ordinal)), all);
        Assert.False(names.Any(n => n.Contains("+RmsNorm", StringComparison.Ordinal)), all);
        Assert.False(names.Any(n => n.StartsWith("fused[Mul] ", StringComparison.Ordinal) || n == "fused[Mul]"), all);
    }

    private static KernelProgram? Lower(ComputeGraph graph)
    {
        var translator = new NvrtcTranslator(89);
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        try
        {
            return GraphLowerer.Lower(segment, new SlangCompiler(translator), new LoweringOptions
            {
                Target = ShaderTarget.Ptx,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
                MaxSharedMemory = 101376,
                ComputeUnits = 128,
                Compile = new CompileOptions { MaxTokens = 4096 },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return null;
        }
    }
}
