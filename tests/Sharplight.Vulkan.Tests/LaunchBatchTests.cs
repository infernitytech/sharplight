using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Launch batches (#476, GraphLowerer.LaunchBatch.cs): the generated elementwise / copy kernels of one dependency level run as one
/// launch. MultiHeadAttention's pre-attention stage of a decode step: rotary q, rotary k computed in its present-key slice behind the
/// past rows (a permuted concatenation input, #437), the past keys' copy, plus a symbolic concatenation along the row axis (a scalar
/// offset argument) and an elementwise group of symbolic rows; a group reading the row concatenation runs in the next level. Steps of 3,
/// 1 and 2 rows against the CPU oracle; with batches on, some launch must be a batch.
/// </summary>
public sealed class LaunchBatchTests
{
    private static (ComputeGraph Graph, Step[] Steps) Build()
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, 16);
        var y = tg.InF("y", TG.T, 16);
        var past = tg.InF("past", 4, 16);
        var q = tg.InF("q", 1, 2, 8);
        var k = tg.InF("k", 1, 2, 8);
        var pastK = tg.InF("past_k", 2, 3, 8);
        var cos = tg.InF("cos", 1, 1, 4);
        var sin = tg.InF("sin", 1, 1, 4);
        Value Rotary(Value v)
        {
            var v1 = tg.B.Slice(v, 2, 0, 4);
            var v2 = tg.B.Slice(v, 2, 4, 4);
            var r1 = tg.B.Binary("Sub", tg.B.Mul(v1, cos), tg.B.Mul(v2, sin));
            var r2 = tg.B.Add(tg.B.Mul(v2, cos), tg.B.Mul(v1, sin));
            return tg.B.Concat(2, r1, r2);
        }

        var sigmoid = tg.B.Unary("Sigmoid", x);
        tg.B.Output("sigmoid", sigmoid);
        var rows = tg.B.Concat(0, past, x);
        tg.B.Output("rows", rows);
        tg.B.Output("squares", tg.B.Mul(rows, rows));
        tg.B.Output("q_rot", Rotary(q));
        tg.B.Output("present_k", tg.B.Concat(1, pastK, tg.B.Permute(Rotary(k), 1, 0, 2)));
        tg.B.Output("next", tg.B.Add(tg.B.Unary("Tanh", sigmoid), tg.B.Unary("Neg", y)));

        int[] counts = [3, 1, 2];
        var steps = counts.Select((n, i) => new Step(n, 0, (x, Rnd.F(n * 16L, 10 + i)), (y, Rnd.F(n * 16L, 20 + i)), (past, Rnd.F(64, 30 + i)),
            (q, Rnd.F(16, 40 + i)), (k, Rnd.F(16, 50 + i)), (pastK, Rnd.F(48, 60 + i)), (cos, Rnd.F(4, 70 + i)), (sin, Rnd.F(4, 80 + i)))).ToArray();
        return (tg.B.Build(), steps);
    }

    [Fact]
    public void PreAttentionStageRunsAsOneLaunch()
    {
        var (g, steps) = Build();
        ICompiledSegment? segment = null;
        Diff.Check("LaunchBatch.pre-attention", g, steps, atol: 1e-5, rtol: 1e-5, maxTokens: 3, inspect: m =>
        {
            segment = m.Segments[0];
            switch (segment)
            {
                case VulkanSegment vulkan:
                    vulkan.Profile = true;
                    break;
                case CudaSegment cuda:
                    cuda.Profile = true;
                    break;
            }
        });
        IReadOnlyCollection<string>? launches = segment switch
        {
            VulkanSegment vulkan => vulkan.ProfileData.Keys,
            CudaSegment cuda => cuda.ProfileData.Keys,
            _ => null,
        };
        if (launches is null || Environment.GetEnvironmentVariable("SHARPLIGHT_NO_LAUNCH_BATCH") == "1")
        {
            return;
        }

        Assert.True(launches.Any(l => l.StartsWith("batch[", StringComparison.Ordinal)), string.Join("; ", launches));
    }

    /// <summary>
    /// Without a device: the batch kernel of the stage (shared pointers with element offsets, the symbolic concatenation's count and
    /// scalar) compiles to SPIR-V, the stage's level is one launch (the batch, then the next level's launch), and its arguments fit the
    /// 128 bytes of push constants every Vulkan device offers.
    /// </summary>
    [Fact]
    public void BatchKernelCompilesToSpirV()
    {
        var (g, _) = Build();
        var segment = new GraphSegment { Graph = g, Index = 0, Nodes = g.Nodes, Inputs = [.. g.Inputs], Outputs = [.. g.Outputs.Values], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            ComputeUnits = 82,
            Compile = new CompileOptions { MaxTokens = 3 },
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_NO_LAUNCH_BATCH") == "1")
        {
            Assert.DoesNotContain(names, n => n.StartsWith("batch[", StringComparison.Ordinal));
            return;
        }

        Assert.Equal(2, names.Count);
        Assert.StartsWith("batch[", names[0], StringComparison.Ordinal);
        var args = program.Launches[0].Args;
        int bytes = args.Sum(a => a is PointerArg ? 8 : 4);
        Assert.True(bytes <= 128, $"{bytes} argument bytes: {string.Join("; ", names)}");
    }
}
