using Sharplight.Architectures;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Hyper-connections with per-token collapse and expansion weights (<see cref="StreamHyperConnections"/>, DeepSeek-V4, Hunyuan v4, Raon,
/// Xing4.0) in few launches (#2820): the collapse Σ_s w_s·X_s is one elementwise chain over per-stream slices of output shape [T, H], and
/// the merge post·y + Σ_j C[j, k]·X_j one chain of output shape [T, N, H] — no [T, N, H] / [T, N, N, H] products written for a ReduceSum.
/// Checked against the CPU on the GPU and in the lowering.
/// </summary>
public sealed class StreamHyperConnectionFusionTests
{
    private const int Streams = 4;
    private const int H = 256;

    private static StreamHyperConnectionOptions Options(int sinkhorn, bool transposed) =>
        new(Streams, 1e-6f, 1e-6f, 2f, 0f, sinkhorn, 1e-6f, 1e-6f, transposed ? 30f : 0f, transposed);

    private static void Module(TG tg, string prefix, int k, int scales)
    {
        tg.RandW(prefix + "fn.weight", DataType.F32, 0.1f, k, Streams * H);
        tg.RandW(prefix + "base", DataType.F32, 0.5f, k);
        tg.RandW(prefix + "scale", DataType.F32, 0.5f, scales);
    }

    /// <summary>A block (collapse, block output, merge) and the final head and mean over the new streams.</summary>
    private static (TG Tg, Value X, Value Y) BuildLayer(StreamHyperConnectionOptions o)
    {
        var tg = new TG();
        var b = tg.B;
        bool mixing = o.SinkhornIterations > 0;
        Module(tg, "a.", (2 * Streams) + (mixing ? Streams * Streams : 0), mixing ? 3 : 2);
        Module(tg, "h.", Streams, 1);
        var x = tg.InF("x", TG.T, Streams * H);
        var y = tg.InF("y", TG.T, H);
        var (input, post, mix) = StreamHyperConnections.Collapse(b, x, "a.", o, H);
        var streams = StreamHyperConnections.Merge(b, x, b.Add(y, input), post, mix, o, H, "attn_residual");
        b.Output("input", input);
        b.Output("streams", streams);
        b.Output("head", StreamHyperConnections.Head(b, streams, "h.", o, H));
        b.Output("mean", StreamHyperConnections.Mean(b, streams, Streams, H));
        return (tg, x, y);
    }

    /// <summary>Collapse, merge (without mixing, with a Sinkhorn mixing matrix, with a transposed one), head and mean on the GPU against the CPU.</summary>
    [Theory]
    [InlineData(1, 0, false)]
    [InlineData(40, 0, false)]
    [InlineData(1, 20, false)]
    [InlineData(300, 20, false)]
    [InlineData(40, 20, true)]
    public void StreamsMatchTheCpu(int t, int sinkhorn, bool transposed)
    {
        Gpu.Require();
        var (tg, x, y) = BuildLayer(Options(sinkhorn, transposed));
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
    /// The per-stream chains on the CPU against the formulas, written out: Merge without mixing, with C (Σ_j C[j, k]·X_j) and transposed
    /// (Σ_j C[k, j]·X_j, Xing4.0), the collapse Σ_s w_s·X_s and the mean.
    /// </summary>
    [Fact]
    public void ChainsMatchTheFormulas()
    {
        const int t = 3;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, Streams * H);
        var y = tg.InF("y", TG.T, H);
        var post = tg.InF("post", TG.T, Streams, 1);
        var mix = tg.InF("mix", TG.T, Streams, Streams);
        var w = tg.InF("w", TG.T, Streams);
        b.Output("plain", StreamHyperConnections.Merge(b, x, y, post, null, Options(0, false), H));
        b.Output("mixed", StreamHyperConnections.Merge(b, x, y, post, mix, Options(20, false), H));
        b.Output("transposed", StreamHyperConnections.Merge(b, x, y, post, mix, Options(20, true), H));
        b.Output("collapsed", StreamHyperConnections.Apply(b, x, w, Options(0, false), H, "collapsed"));
        b.Output("mean", StreamHyperConnections.Mean(b, x, Streams, H));
        float[] xv = Rnd.F(t * Streams * H, 1), yv = Rnd.F(t * H, 2), pv = Rnd.F(t * Streams, 3), cv = Rnd.F(t * Streams * Streams, 4), wv = Rnd.F(t * Streams, 5);
        var got = Diff.RunCpu(b.Build(), [new Step(t, 0, (x, xv), (y, yv), (post, pv), (mix, cv), (w, wv))])[0];

        var want = new List<float>();
        float X(int r, int s, int i) => xv[(((r * Streams) + s) * H) + i];
        float C(int r, int i, int j) => cv[(((r * Streams) + i) * Streams) + j];
        foreach (int mode in new[] { 0, 1, 2 })
        {
            for (int r = 0; r < t; r++)
            {
                for (int k = 0; k < Streams; k++)
                {
                    for (int i = 0; i < H; i++)
                    {
                        double v = pv[(r * Streams) + k] * yv[(r * H) + i];
                        for (int j = 0; j < Streams; j++)
                        {
                            v += mode == 0 ? (j == k ? X(r, j, i) : 0) : (mode == 1 ? C(r, j, k) : C(r, k, j)) * X(r, j, i);
                        }

                        want.Add((float)v);
                    }
                }
            }
        }

        foreach (bool mean in new[] { false, true })
        {
            for (int r = 0; r < t; r++)
            {
                for (int i = 0; i < H; i++)
                {
                    double v = 0;
                    for (int s = 0; s < Streams; s++)
                    {
                        v += (mean ? 1.0 / Streams : wv[(r * Streams) + s]) * X(r, s, i);
                    }

                    want.Add((float)v);
                }
            }
        }

        Assert.Equal(want.Count, got.Length);
        for (int i = 0; i < want.Count; i++)
        {
            Assert.True(Math.Abs(got[i] - want[i]) <= 1e-4 * (1 + Math.Abs(want[i])), $"[{i}] {got[i]} vs {want[i]}");
        }
    }

    /// <summary>
    /// The lowering (NVRTC only, no device): the collapses (block input, head) and the mean are <c>fused[Mul,Mul,Add,…]</c> /
    /// <c>fused[Add,…]</c> launches and the merge one <c>fused[Mul,Mul,Add,…]</c> launch with the mixing products; the only ReduceSums left
    /// are the Sinkhorn normalizations of the [T, N, N] matrix.
    /// </summary>
    [Theory]
    [InlineData(0, false)]
    [InlineData(20, false)]
    [InlineData(20, true)]
    public void MergeAndCollapseAreOneChainEach(int sinkhorn, bool transposed)
    {
        var (tg, _, _) = BuildLayer(Options(sinkhorn, transposed));
        var program = Lower(tg.B.Build());
        if (program is null)
        {
            return;
        }

        var names = program.Launches.Where(l => l.Select(new Bindings(new Dictionary<string, long> { ["T"] = 2048 })) is not null).Select(l => l.Name).ToList();
        string all = string.Join("; ", names);
        int adds = sinkhorn > 0 ? Streams : 1;
        string merge = "fused[Mul" + string.Concat(Enumerable.Repeat(sinkhorn > 0 ? ",Mul,Add" : ",Add", adds)) + "]";
        Assert.True(names.Any(n => n.StartsWith(merge, StringComparison.Ordinal)), $"{merge} missing: {all}");
        string collapse = "fused[Mul" + string.Concat(Enumerable.Repeat(",Mul,Add", Streams - 1));
        Assert.True(names.Count(n => n.Contains(collapse, StringComparison.Ordinal)) >= 2, $"{collapse} x2 missing: {all}");
        int reduces = sinkhorn > 0 ? 2 * sinkhorn - 1 : 0;
        Assert.True(names.Count(n => n.Contains("ReduceSum", StringComparison.Ordinal)) <= reduces, all);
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
