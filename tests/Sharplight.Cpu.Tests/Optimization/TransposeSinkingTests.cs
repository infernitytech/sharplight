using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>Permutations move past elementwise ops and normalizations until they cancel, merge or become a product's transposed operand.</summary>
public class TransposeSinkingTests
{
    private static Dictionary<Value, byte[]> Inputs(ComputeGraph g)
        => g.Inputs.Select((v, i) => (v, data: Bytes(Kit.Rand((int)v.Shape.Elements(), 30 + i, 2f)))).ToDictionary(e => e.v, e => e.data);

    [Fact]
    public void RoundTripThroughElementwiseOpsCancels()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 4, 3, 5);
        var y = b.Permute(x, 0, 2, 3, 1);
        y = b.Mul(b.Unary("Relu", y), Scalar(b, 0.5f));
        y = b.Add(y, ConstF(b, "bias", Kit.Rand(4, 9), 4));
        b.Output("y", b.Permute(y, 0, 3, 1, 2));
        var g = b.Build();

        var sunk = new TransposeSinking().Run(g);
        Assert.NotSame(g, sunk);

        var optimized = Optimize(g);
        Assert.Equal(0, Count(optimized, "Permute"));
        Assert.Equal(["Relu", "Mul", "Add"], optimized.Nodes.Select(n => n.Op.Name));
        AssertSameResults(g, optimized, Inputs(g));
    }

    [Fact]
    public void BinaryOpOfTwoEqualPermutationsMovesBoth()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 4, 6);
        var r = tg.InF("r", 2, 4, 6);
        var y = b.Add(b.Permute(x, 1, 0, 2), b.Permute(r, 1, 0, 2));
        b.Output("y", b.Permute(b.Unary("Tanh", y), 1, 0, 2));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(0, Count(optimized, "Permute"));
        AssertSameResults(g, optimized, Inputs(g));
    }

    [Fact]
    public void NormalizationKeepingTheLastAxisLetsAPermutationThrough()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 3, 4, 8);
        var y = b.Emit1("Softmax", [b.Permute(x, 1, 0, 2)]);
        b.Output("y", b.Permute(y, 1, 0, 2));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["Softmax"], optimized.Nodes.Select(n => n.Op.Name));
        AssertSameResults(g, optimized, Inputs(g));
    }

    [Fact]
    public void ChainsMergeIntoOnePermutation()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 3, 4, 5);
        var y = b.Unary("Sigmoid", b.Permute(x, 0, 2, 1, 3));
        b.Output("y", b.Permute(y, 3, 1, 2, 0));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(1, Count(optimized, "Permute"));
        AssertSameResults(g, optimized, Inputs(g));
    }

    [Fact]
    public void TransposedProductOperandBecomesTheTransposeFlag()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", 2, 4, 8);
        var k = tg.InF("k", 2, 6, 8);
        var kt = b.Scale(b.Permute(k, 0, 2, 1), 0.5f);
        b.Output("y", b.Emit1("BatchMatMul", [q, kt]));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(0, Count(optimized, "Permute"));
        var product = optimized.Nodes.Single(n => n.Op.Name == "BatchMatMul");
        Assert.True(product.Attributes.Get("trans_b", false));
        AssertSameResults(g, optimized, Inputs(g));
    }

    [Fact]
    public void PermutationWithoutAnEndStays()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 4, 6);
        b.Output("y", b.Unary("Relu", b.Permute(x, 2, 0, 1)));
        var g = b.Build();

        Assert.Same(g, new TransposeSinking().Run(g));
    }

    [Fact]
    public void NormalizationOverAMovedAxisStopsThePermutation()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 3, 4, 8);
        var y = b.Emit1("Softmax", [b.Permute(x, 0, 2, 1)]);
        b.Output("y", b.Permute(y, 0, 2, 1));
        var g = b.Build();

        Assert.Same(g, new TransposeSinking().Run(g));
    }

    [Fact]
    public void ValueReadTwiceOnTheWayStopsThePermutation()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 4, 6);
        var relu = b.Unary("Relu", b.Permute(x, 1, 0, 2));
        b.Output("y", b.Permute(relu, 1, 0, 2));
        b.Output("relu", relu);
        var g = b.Build();

        Assert.Same(g, new TransposeSinking().Run(g));
    }

    [Fact]
    public void ComputedOperandOfAnotherLayoutStopsThePermutation()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 4, 6);
        var other = tg.InF("o", 4, 2, 6);
        var y = b.Add(b.Permute(x, 1, 0, 2), other);
        b.Output("y", b.Permute(y, 1, 0, 2));
        var g = b.Build();

        Assert.Same(g, new TransposeSinking().Run(g));
    }
}
