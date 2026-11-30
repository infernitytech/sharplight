using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Softmax-weighted sums (#425): a Softmax, the Mul of its probabilities and the ReduceSum over the softmax axis run as one
/// <c>softmax_wsum</c> launch. RAFT's mask upsampling (softmax over axis 2 of [N, 1, 9, 8, 8, H, W], times the unfolded flow
/// [N, 2, 9, 1, 1, H, W], summed over axis 2), a last-axis form with a scale and the factors swapped, and a softmax that is also
/// read elsewhere (no fold), over a symbolic batch against the CPU oracle.
/// </summary>
public sealed class SoftmaxWeightedSumTests
{
    private static void Check(string what, ComputeGraph g, Step[] steps, bool folded)
    {
        ICompiledSegment? segment = null;
        Diff.Check("SoftmaxWeightedSum", g, steps, atol: 1e-5, rtol: 1e-4, maxTokens: 3, what: what, inspect: m =>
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
        IReadOnlyCollection<string>? names = segment switch
        {
            VulkanSegment vulkan => vulkan.ProfileData.Keys,
            CudaSegment cuda => cuda.ProfileData.Keys,
            _ => null,
        };
        if (names is null || Environment.GetEnvironmentVariable("SHARPLIGHT_NO_SOFTMAX_WSUM") is { Length: > 0 } and not "0")
        {
            return;
        }

        bool fused = names.Any(n => n.StartsWith("softmax-wsum", StringComparison.Ordinal));
        bool separate = names.Any(n => n.StartsWith("softmax ", StringComparison.Ordinal) || n.StartsWith("reduce-", StringComparison.Ordinal));
        Assert.True(folded ? fused && !separate : !fused, $"{what}: launches [{string.Join("; ", names)}]");
    }

    /// <summary>RAFT's convex upsampling: softmax over a middle axis (through the translator's Permute pair), broadcast flow factor.</summary>
    [Fact]
    public void MaskUpsampling()
    {
        Gpu.Require();
        var tg = new TG();
        var mask = tg.InF("mask", TG.T, 1, 9, 4, 4, 5, 6);
        var flow = tg.InF("flow", TG.T, 2, 9, 1, 1, 5, 6);
        int[] swap = [0, 1, 6, 3, 4, 5, 2];
        var probabilities = tg.B.Permute(tg.B.Emit1("Softmax", [tg.B.Permute(mask, swap)]), swap);
        var y = tg.B.Emit1("Reduce", [tg.B.Mul(probabilities, flow)], Attributes.From(("mode", "sum"), ("axes", new long[] { 2 }), ("keepdims", false)));
        tg.B.Output("y", y);
        int[] batches = [3, 3, 1];
        var steps = batches.Select((n, i) => new Step(n, 0, (mask, Rnd.F((long)n * 9 * 16 * 30, 10 + i)), (flow, Rnd.F((long)n * 2 * 9 * 30, 20 + i)))).ToArray();
        Check("raft", tg.B.Build(), steps, folded: true);
    }

    /// <summary>Softmax over the last axis with a scale, the weighted values as the Mul's first factor, keepdims.</summary>
    [Fact]
    public void LastAxisScaled()
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, 5, 12);
        var v = tg.InF("v", TG.T, 5, 12);
        var p = tg.B.Emit1("Softmax", [x], Attributes.From(("scale", 0.5f)));
        tg.B.Output("y", tg.B.Emit1("Reduce", [tg.B.Mul(v, p)], Attributes.From(("mode", "sum"), ("axes", new long[] { 2 }), ("keepdims", true))));
        int[] batches = [2, 3];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * 60, 30 + i)), (v, Rnd.F((long)n * 60, 40 + i)))).ToArray();
        Check("last axis", tg.B.Build(), steps, folded: true);
    }

    /// <summary>The probabilities are also a graph output: the three ops keep their own launches.</summary>
    [Fact]
    public void ProbabilitiesReadElsewhere()
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, 4, 9);
        var v = tg.InF("v", TG.T, 4, 9);
        var p = tg.B.Emit1("Softmax", [x]);
        tg.B.Output("p", p);
        tg.B.Output("y", tg.B.Emit1("Reduce", [tg.B.Mul(p, v)], Attributes.From(("mode", "sum"), ("axes", new long[] { 2 }), ("keepdims", false))));
        var steps = new[] { new Step(3, 0, (x, Rnd.F(3 * 36, 50)), (v, Rnd.F(3 * 36, 51))) };
        Check("shared", tg.B.Build(), steps, folded: false);
    }
}
