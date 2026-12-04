using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>RMS normalization written out with elementary ops becomes one RmsNorm node, with a following weight absorbed.</summary>
public class RmsNormFusionTests
{
    private const int D = 16;
    private const float Eps = 1e-6f;

    public static TheoryData<string> Forms => new()
    {
        "sqrt-div",
        "rsqrt-mul",
        "pow-minus-half-mul",
        "pow-half-div",
        "recip-sqrt-mul",
        "one-over-sqrt-mul",
        "mul-square",
        "square-op",
        "scale-eps",
        "eps-first",
        "reciprocal-first",
    };

    private static Value Mean(GraphBuilder b, Value x, bool keepdims = true, long axis = -1)
        => b.Emit1("Reduce", [x], Attributes.From(("mode", "mean"), ("axes", new[] { axis }), ("keepdims", keepdims)));

    /// <summary>Builds the normalization of x [4, D]; <paramref name="mutate"/> names a near miss.</summary>
    private static (ComputeGraph Graph, Value X) Build(string form, string? mutate = null, bool weight = false, float eps = Eps)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var other = tg.InF("other", 4, D);
        var square = form switch
        {
            "mul-square" => b.Mul(x, x),
            "square-op" => b.Unary("Square", x),
            _ => b.Binary("Pow", mutate == "other-square" ? other : x, Scalar(b, mutate == "cube" ? 3 : 2)),
        };

        var ms = Mean(b, square, axis: mutate == "axis0" ? 0 : -1, keepdims: true);
        var veps = form switch
        {
            "scale-eps" => b.Scale(ms, 1, eps),
            "eps-first" => b.Add(Scalar(b, eps), ms),
            _ => mutate == "eps-mul" ? b.Mul(ms, Scalar(b, eps)) : b.Add(ms, Scalar(b, eps)),
        };

        Value y = form switch
        {
            "sqrt-div" or "mul-square" or "square-op" or "scale-eps" or "eps-first" => b.Binary("Div", x, b.Unary("Sqrt", veps)),
            "rsqrt-mul" => b.Mul(x, b.Unary("Rsqrt", veps)),
            "pow-minus-half-mul" => b.Mul(x, b.Binary("Pow", veps, Scalar(b, -0.5f))),
            "pow-half-div" => b.Binary("Div", x, b.Binary("Pow", veps, Scalar(b, 0.5f))),
            "recip-sqrt-mul" => b.Mul(x, b.Unary("Recip", b.Unary("Sqrt", veps))),
            "one-over-sqrt-mul" => b.Mul(x, b.Binary("Div", Scalar(b, 1), b.Unary("Sqrt", veps))),
            "reciprocal-first" => b.Mul(b.Unary("Rsqrt", veps), x),
            _ => throw new ArgumentException(form),
        };

        if (weight)
        {
            y = b.Mul(y, ConstF(b, "gamma", Kit.Rand(D, 5), D));
        }

        b.Output("y", y);
        return (b.Build(), x);
    }

    private static Dictionary<Value, float[]> Input(ComputeGraph g)
        => g.Inputs.ToDictionary(v => v, v => Kit.Rand(4 * D, v.Name.Length + 11, 2f));

    [Theory]
    [MemberData(nameof(Forms))]
    public void NormalizationBecomesRmsNorm(string form)
    {
        var (g, x) = Build(form);

        var fused = new RmsNormFusion().Run(g);

        Assert.NotSame(g, fused);
        var node = fused.Nodes.Single(n => n.Op.Name == "RmsNorm");
        Assert.Same(x, node.Inputs[0]);
        Assert.Single(node.Inputs);
        Assert.Equal(Eps, node.Attributes.Get("eps", 0f), 9);

        var optimized = Optimize(g);
        Assert.Equal(["RmsNorm"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(g));
    }

    [Theory]
    [InlineData("sqrt-div")]
    [InlineData("rsqrt-mul")]
    [InlineData("square-op")]
    public void FollowingWeightIsAbsorbed(string form)
    {
        var (g, x) = Build(form, weight: true);

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Equal("RmsNorm", node.Op.Name);
        Assert.Equal(2, node.Inputs.Length);
        Assert.Same(x, node.Inputs[0]);
        Assert.Equal(new Shape(D), node.Inputs[1].Shape);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void WeightOnTheLeftIsAbsorbed()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var normalized = b.Mul(x, b.Unary("Rsqrt", b.Add(Mean(b, b.Mul(x, x)), Scalar(b, Eps))));
        b.Output("y", b.Mul(ConstF(b, "gamma", Kit.Rand(D, 5), 1, D), normalized));
        var g = b.Build();

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Equal(2, node.Inputs.Length);
        Assert.Equal(new Shape(D), node.Inputs[1].Shape);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void WeightVectorIsAbsorbedAsItIs()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var gamma = tg.WF("gamma", Kit.Rand(D, 5), D);
        var normalized = b.Mul(x, b.Unary("Rsqrt", b.Add(Mean(b, b.Mul(x, x)), Scalar(b, Eps))));
        b.Output("y", b.Mul(normalized, gamma));
        var g = b.Build();

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Same(gamma.Weight, node.Inputs[1].Weight);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void VectorOfTheWrongSizeStaysAMultiplication()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var normalized = b.Mul(x, b.Unary("Rsqrt", b.Add(Mean(b, b.Mul(x, x)), Scalar(b, Eps))));
        b.Output("y", b.Mul(normalized, ConstF(b, "col", Kit.Rand(4, 5), 4, 1)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["RmsNorm", "Mul"], optimized.Nodes.Select(n => n.Op.Name));
        Assert.Single(optimized.Nodes[0].Inputs);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void GemmaOnePlusWeightIsAnOrdinaryVector()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var normalized = b.Mul(x, b.Unary("Rsqrt", b.Add(Mean(b, b.Mul(x, x)), Scalar(b, Eps))));
        var w = b.Add(ConstF(b, "w", Kit.Rand(D, 5), D), Scalar(b, 1));
        b.Output("y", b.Mul(normalized, w));
        var g = b.Build();

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Equal("RmsNorm", node.Op.Name);
        Assert.Equal(2, node.Inputs.Length);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void LayerNormFormIsNotMistakenForRmsNorm()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var d = b.Sub(x, Mean(b, x));
        b.Output("y", b.Mul(d, b.Unary("Rsqrt", b.Add(Mean(b, b.Mul(d, d)), Scalar(b, Eps)))));
        var g = b.Build();

        Assert.Same(g, new RmsNormFusion().Run(g));
        var optimized = Optimize(g);
        Assert.Equal(["LayerNorm"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(g));
    }

    [Theory]
    [InlineData("axis0")]
    [InlineData("other-square")]
    [InlineData("cube")]
    [InlineData("eps-mul")]
    public void NearMissIsLeftAlone(string mutate)
    {
        var (g, _) = Build("rsqrt-mul", mutate);

        Assert.Same(g, new RmsNormFusion().Run(g));
    }

    [Fact]
    public void MeanWithoutKeepdimsIsLeftAlone()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var ms = b.Emit1("Reduce", [b.Mul(x, x)], Attributes.From(("mode", "mean"), ("axes", new[] { -1L }), ("keepdims", false)));
        var r = b.Unary("Rsqrt", b.Add(ms, Scalar(b, Eps)));
        b.Output("y", b.Mul(x, b.Emit1("Reshape", [r], Attributes.From(("shape", new long[] { 4, 1 })))));
        var g = b.Build();

        Assert.Same(g, new RmsNormFusion().Run(g));
    }

    [Fact]
    public void NormalizationOfAnotherValueIsLeftAlone()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var other = tg.InF("other", 4, D);
        b.Output("y", b.Mul(x, b.Unary("Rsqrt", b.Add(Mean(b, b.Mul(other, other)), Scalar(b, Eps)))));
        var g = b.Build();

        Assert.Same(g, new RmsNormFusion().Run(g));
    }
}
