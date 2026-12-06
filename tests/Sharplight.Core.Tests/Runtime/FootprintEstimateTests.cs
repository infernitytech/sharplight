using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>
/// <see cref="PlacementPlanner.Estimate(ComputeGraph, CompileOptions, int, long, long)"/>: the activation bound of a decoder does not grow with the shared KV cache, whose few large
/// buffers need no scratch of their own (a share of a 92 GB default pool made the host shrink the pool too far, benchmarks.md §105);
/// the arena part is the peak of the values alive at once, views keeping their sources alive (#1153).
/// </summary>
public sealed class FootprintEstimateTests
{
    [Fact]
    public void ActivationsDoNotGrowWithTheKvPool()
    {
        var graph = CachedAttention();
        var options = new CompileOptions { MaxTokens = 64, ContextLength = 256 };
        var small = PlacementPlanner.Estimate(graph, options, slots: 8, kvCacheRows: 1024);
        var large = PlacementPlanner.Estimate(graph, options, slots: 8, kvCacheRows: 1024 * 1024);

        Assert.Equal(1024L * 1024 / 1024 * small.StateBytes, large.StateBytes);
        Assert.Equal(small.ActivationBytes, large.ActivationBytes);
    }

    [Fact]
    public void ArenaIsThePeakOfLiveValues()
    {
        // a and b (4 KiB each) stay alive through their reshapes until c (4 KiB) reads both; d is the graph output (a buffer of its own).
        var b = new GraphBuilder("chain", _ => null);
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(64, 16));
        var a = b.Silu(x);
        var bb = b.Silu(a);
        var c = b.Add(b.Reshape(bb, 1024), b.Reshape(a, 1024));
        b.Output("d", b.Silu(c));
        var graph = b.Build();
        var options = new CompileOptions { MaxTokens = 1, ContextLength = 1 };

        Assert.Equal(3 * 4096, ActivationLiveness.PeakBytes(graph, options));
        Assert.Equal(3 * 4096 * 3 / 2, PlacementPlanner.EstimateArena(graph, options));
        // The input x and the output d (4 KiB each), the arena, the 256 MiB granule.
        Assert.Equal(2 * 4096 + (3 * 4096 * 3 / 2) + (256L << 20), PlacementPlanner.Estimate(graph, options).ActivationBytes);
    }

    private static ComputeGraph CachedAttention()
    {
        var b = new GraphBuilder("attn", _ => null);
        var t = Dim.Sym("T");
        var q = b.Input("q", InputRole.Other, DataType.F32, new Shape(t, 4, 16));
        var k = b.Input("k", InputRole.Other, DataType.F32, new Shape(t, 2, 16));
        var v = b.Input("v", InputRole.Other, DataType.F32, new Shape(t, 2, 16));
        var kc = b.State(new StateDefinition { Name = "kc", Type = DataType.F16, Shape = new Shape(Dim.Sym("ctx"), 2, 16), Kind = StateKind.KeyCache });
        var vc = b.State(new StateDefinition { Name = "vc", Type = DataType.F16, Shape = new Shape(Dim.Sym("ctx"), 2, 16), Kind = StateKind.ValueCache });
        b.CacheWrite(kc, k);
        b.CacheWrite(vc, v);
        b.RuntimeScalar("n_past");
        b.Output("o", b.Emit1("CachedAttention", [q, kc, vc], Attributes.From([("scale", 0.25f), ("offset", "n_past")])));
        return b.Build();
    }
}
