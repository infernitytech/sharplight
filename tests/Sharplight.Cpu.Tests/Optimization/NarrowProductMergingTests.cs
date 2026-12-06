using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// Narrow sibling products of one x (#1214: a gated DeltaNet layer's β / α projections) become one product over the concatenated weight
/// rows and a slice per member. Each output column is the same weight row times the same x row, so the CPU results are those of the
/// separate products bit for bit.
/// </summary>
public class NarrowProductMergingTests
{
    private const int K = 64;

    private static byte[] Bf16(float[] values)
    {
        var bytes = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), (ushort)(BitConverter.SingleToUInt32Bits(values[i]) >> 16));
        }

        return bytes;
    }

    private static byte[] F16(float[] values)
    {
        var bytes = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), (Half)values[i]);
        }

        return bytes;
    }

    /// <summary>The test graph with the outputs named in <paramref name="only"/> (all when null).</summary>
    private static (ComputeGraph Graph, Value X) Build(bool narrowOutput = false, string[]? only = null)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", TestGraph.T, K);
        bool Wanted(string name) => only is null || only.Contains(name);
        if (Wanted("beta"))
        {
            var beta = tg.W("beta", DataType.BF16, new Shape(12, K), Bf16(Kit.Rand(12 * K, 1, 0.2f)));
            var product = b.MatMul(x, beta);
            b.Output("beta", narrowOutput ? product : b.Sigmoid(product));
        }

        if (Wanted("alpha"))
        {
            var alpha = tg.W("alpha", DataType.BF16, new Shape(20, K), Bf16(Kit.Rand(20 * K, 2, 0.2f)));
            b.Output("alpha", b.Softplus(b.MatMul(x, alpha)));
        }

        if (Wanted("wide"))
        {
            b.Output("wide", b.Silu(b.MatMul(x, tg.W("wide", DataType.BF16, new Shape(256, K), Bf16(Kit.Rand(256 * K, 3, 0.2f))))));
        }

        if (Wanted("half"))
        {
            b.Output("half", b.Sigmoid(b.MatMul(x, tg.W("half", DataType.F16, new Shape(8, K), F16(Kit.Rand(8 * K, 4, 0.2f))))));
        }

        return (b.Build(), x);
    }

    [Fact]
    public void NarrowSiblingsBecomeOneProductWithTheSameResults()
    {
        var (g, x) = Build();

        var merged = NarrowProductMerging.Merge(g);

        // β and α (bf16, 12 + 20 rows) share one product; the wide one and the f16 one keep theirs.
        Assert.Equal(3, Count(merged, "MatMul"));
        Assert.Equal(2, Count(merged, "Slice"));
        Assert.Contains(merged.Nodes, n => n.Op.Name == "MatMul" && n.Inputs[1].Shape[0].Fixed == 32 && n.Inputs[1].Type == DataType.BF16);

        // Against graphs of one product each (nothing to merge there), bit for bit.
        var data = Bytes(Kit.Rand(7 * K, 9));
        using var compiled = Kit.Compile(g);
        compiled.SetInput(x, data);
        compiled.Run(Kit.P(7));
        foreach (var name in new[] { "beta", "alpha", "wide", "half" })
        {
            var (single, singleX) = Build(only: [name]);
            Assert.Same(single, NarrowProductMerging.Merge(single));
            using var reference = Kit.Compile(single);
            reference.SetInput(singleX, data);
            reference.Run(Kit.P(7));
            var v = g.Outputs[name];
            var expected = new byte[v.Type.ByteSize(v.Shape.Elements(Kit.P(7).Symbols))];
            var actual = new byte[expected.Length];
            reference.GetOutput(name, expected);
            compiled.GetOutput(name, actual);
            Assert.True(expected.AsSpan().SequenceEqual(actual), $"output '{name}' differs after merging");
        }
    }

    /// <summary>
    /// The pieces of a split weight (#747, 64-row pieces of an f32 [256, K] weight) are narrow siblings of one x, but stay apart (#1889):
    /// merged, placement would split the weight again behind a Slice → Concat copy instead of the in-place column stores (#759).
    /// </summary>
    [Fact]
    public void PiecesOfASplitWeightStayApart()
    {
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, K);
        var w = tg.W("w", DataType.F32, new Shape(256, K), System.Runtime.InteropServices.MemoryMarshal.AsBytes(Kit.Rand(256 * K, 5, 0.2f).AsSpan()).ToArray());
        tg.B.Output("y", tg.B.Silu(tg.B.MatMul(x, w)));
        var split = WeightSplitting.Split(tg.B.Build(), 64 * K * 4);
        Assert.Equal(4, split.Nodes.Count(n => n.Op.Name == "MatMul"));

        Assert.Same(split, NarrowProductMerging.Merge(split));
    }

    [Fact]
    public void ProductsThatAreGraphOutputsStayApart()
    {
        var (g, _) = Build(narrowOutput: true);

        Assert.Same(g, NarrowProductMerging.Merge(g));
    }

    [Fact]
    public void EveryCompilationOfOneModelSharesTheMergedWeight()
    {
        var (g, _) = Build();

        var a = NarrowProductMerging.Merge(g).Weights.Single(v => v.Shape[0].Fixed == 32);
        var b = NarrowProductMerging.Merge(g).Weights.Single(v => v.Shape[0].Fixed == 32);

        Assert.Same(a.Weight!.Source, b.Weight!.Source);
    }

    [Fact]
    public void AnotherCopyOfTheModelResolvesTheMergedWeightByName()
    {
        // A segment worker reads the coordinator's merged products by name (#1524): it resolves the members in its own copy and gets the
        // same merged weight (same name, type, shape and source) the merge gives.
        var (g, _) = Build();
        var mergedWeight = NarrowProductMerging.Merge(g).Weights.Single(v => v.Shape[0].Fixed == 32).Weight!;
        var own = g.Weights.Select(v => v.Weight!).ToDictionary(w => w.Name, StringComparer.Ordinal);

        var resolved = NarrowProductMerging.Resolve(mergedWeight.Name, own.GetValueOrDefault);

        Assert.NotNull(resolved);
        Assert.Equal("beta+alpha", resolved.Name);
        Assert.Equal(mergedWeight.Shape, resolved.Shape);
        Assert.Same(mergedWeight.Source, resolved.Source);
        Assert.Null(NarrowProductMerging.Resolve("beta", own.GetValueOrDefault));
        Assert.Null(NarrowProductMerging.Resolve("beta+missing", own.GetValueOrDefault));
        Assert.Null(NarrowProductMerging.Resolve("beta+half", own.GetValueOrDefault));
    }
}
