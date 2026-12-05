using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>Layer normalization written out with elementary ops becomes one LayerNorm node, with a following scale and bias absorbed.</summary>
public class LayerNormFusionTests
{
    private const int D = 16;
    private const float Eps = 1e-5f;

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
    private static (ComputeGraph Graph, Value X) Build(string form, string? mutate = null, int tail = 0, float eps = Eps)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var other = tg.InF("other", 4, D);
        var mean = mutate == "other-mean" ? Mean(b, other) : Mean(b, x, axis: mutate == "axis0" ? 0 : -1);
        var d = b.Sub(x, mean);
        var square = form switch
        {
            "mul-square" => b.Mul(d, d),
            "square-op" => b.Unary("Square", d),
            _ => b.Binary("Pow", d, Scalar(b, 2)),
        };

        var variance = mutate == "raw-square" ? Mean(b, b.Mul(x, x)) : Mean(b, square);
        var veps = form switch
        {
            "scale-eps" => b.Scale(variance, 1, eps),
            "eps-first" => b.Add(Scalar(b, eps), variance),
            _ => b.Add(variance, Scalar(b, eps)),
        };

        Value y = form switch
        {
            "sqrt-div" or "mul-square" or "square-op" or "scale-eps" or "eps-first" => b.Binary("Div", d, b.Unary("Sqrt", veps)),
            "rsqrt-mul" => b.Mul(d, b.Unary("Rsqrt", veps)),
            "pow-minus-half-mul" => b.Mul(d, b.Binary("Pow", veps, Scalar(b, -0.5f))),
            "pow-half-div" => b.Binary("Div", d, b.Binary("Pow", veps, Scalar(b, 0.5f))),
            "recip-sqrt-mul" => b.Mul(d, b.Unary("Recip", b.Unary("Sqrt", veps))),
            "one-over-sqrt-mul" => b.Mul(d, b.Binary("Div", Scalar(b, 1), b.Unary("Sqrt", veps))),
            "reciprocal-first" => b.Mul(b.Unary("Rsqrt", veps), d),
            _ => throw new ArgumentException(form),
        };

        if (tail >= 1)
        {
            y = b.Mul(y, ConstF(b, "gamma", Kit.Rand(D, 5), D));
        }

        if (tail >= 2)
        {
            y = b.Add(y, ConstF(b, "beta", Kit.Rand(D, 6), D));
        }

        b.Output("y", y);
        return (b.Build(), x);
    }

    private static Dictionary<Value, float[]> Input(ComputeGraph g)
        => g.Inputs.ToDictionary(v => v, v => Kit.Rand(4 * D, v.Name.Length + 11, 2f));

    [Theory]
    [MemberData(nameof(Forms))]
    public void NormalizationBecomesLayerNorm(string form)
    {
        var (g, x) = Build(form);

        var fused = new LayerNormFusion().Run(g);

        Assert.NotSame(g, fused);
        var node = fused.Nodes.Single(n => n.Op.Name == "LayerNorm");
        Assert.Same(x, node.Inputs[0]);
        AssertOnesScale(node);
        Assert.Equal(Eps, node.Attributes.Get("eps", 0f), 9);

        var optimized = Optimize(g);
        Assert.Equal(["LayerNorm"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(g));
    }

    [Theory]
    [InlineData("sqrt-div")]
    [InlineData("rsqrt-mul")]
    [InlineData("square-op")]
    public void FollowingScaleAndBiasAreAbsorbed(string form)
    {
        var (g, x) = Build(form, tail: 2);

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Equal("LayerNorm", node.Op.Name);
        Assert.Equal(3, node.Inputs.Length);
        Assert.Same(x, node.Inputs[0]);
        Assert.All(node.Inputs.Skip(1), v => Assert.Equal(new Shape(D), v.Shape));
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void ScaleWithoutBiasIsAbsorbed()
    {
        var (g, _) = Build("rsqrt-mul", tail: 1);

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Equal(2, node.Inputs.Length);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void ScaleAndBiasOfTheFormOneByDAreAbsorbed()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var d = b.Sub(x, Mean(b, x));
        var veps = b.Add(Mean(b, b.Mul(d, d)), Scalar(b, Eps));
        var y = b.Mul(d, b.Unary("Rsqrt", veps));
        y = b.Add(b.Mul(y, ConstF(b, "gamma", Kit.Rand(D, 5), 1, D)), ConstF(b, "beta", Kit.Rand(D, 6), 1, D));
        b.Output("y", y);
        var g = b.Build();

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Equal(3, node.Inputs.Length);
        Assert.All(node.Inputs.Skip(1), v => Assert.Equal(new Shape(D), v.Shape));
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void WeightVectorsAreAbsorbedAsTheyAre()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var d = b.Sub(x, Mean(b, x));
        var veps = b.Add(Mean(b, b.Mul(d, d)), Scalar(b, Eps));
        var gamma = tg.WF("gamma", Kit.Rand(D, 5), D);
        var beta = tg.WF("beta", Kit.Rand(D, 6), D);
        b.Output("y", b.Add(b.Mul(b.Mul(d, b.Unary("Rsqrt", veps)), gamma), beta));
        var g = b.Build();

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Same(gamma.Weight, node.Inputs[1].Weight);
        Assert.Same(beta.Weight, node.Inputs[2].Weight);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void ScaleOfTheWrongSizeStaysAMultiplication()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var d = b.Sub(x, Mean(b, x));
        var veps = b.Add(Mean(b, b.Mul(d, d)), Scalar(b, Eps));
        b.Output("y", b.Mul(b.Mul(d, b.Unary("Rsqrt", veps)), ConstF(b, "col", Kit.Rand(4, 5), 4, 1)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["LayerNorm", "Mul"], optimized.Nodes.Select(n => n.Op.Name));
        AssertOnesScale(optimized.Nodes[0]);
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void NormalizedValueWithAnotherReaderKeepsItsMultiplication()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var d = b.Sub(x, Mean(b, x));
        var veps = b.Add(Mean(b, b.Mul(d, d)), Scalar(b, Eps));
        var normalized = b.Mul(d, b.Unary("Rsqrt", veps));
        b.Output("y", b.Mul(normalized, ConstF(b, "gamma", Kit.Rand(D, 5), D)));
        b.Output("raw", normalized);
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(1, Count(optimized, "LayerNorm"));
        Assert.Equal(1, Count(optimized, "Mul"));
        AssertOnesScale(optimized.Nodes.Single(n => n.Op.Name == "LayerNorm"));
        AssertClose(g, optimized, Input(g));
    }

    [Theory]
    [InlineData("axis0")]
    [InlineData("other-mean")]
    [InlineData("raw-square")]
    public void NearMissesDoNotFuse(string mutate)
    {
        var (g, _) = Build("sqrt-div", mutate);

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    [Fact]
    public void MeansWithoutKeepdimsDoNotFuse()
    {
        // A square [4, 4] input, so that the [4] means still broadcast against it.
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 4);
        var d = b.Sub(x, Mean(b, x, keepdims: false));
        var veps = b.Add(Mean(b, b.Mul(d, d), keepdims: false), Scalar(b, Eps));
        b.Output("y", b.Mul(d, b.Unary("Rsqrt", veps)));
        var g = b.Build();

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    /// <summary>
    /// Channels-first layer normalization of x (mean over <paramref name="axis"/>, keepdims), with the affine vectors
    /// <paramref name="scale"/> / <paramref name="bias"/> applied when given.
    /// </summary>
    private static Value ChannelsFirst(GraphBuilder b, Value x, long axis, Value? scale = null, Value? bias = null, long varianceAxis = long.MinValue)
    {
        var d = b.Sub(x, Mean(b, x, axis: axis));
        var veps = b.Add(Mean(b, b.Binary("Pow", d, Scalar(b, 2)), axis: varianceAxis == long.MinValue ? axis : varianceAxis), Scalar(b, Eps));
        Value y = b.Binary("Div", d, b.Unary("Sqrt", veps));
        if (scale is not null)
        {
            y = b.Mul(y, scale);
        }

        if (bias is not null)
        {
            y = b.Add(y, bias);
        }

        return y;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-3)]
    public void ChannelsFirstNormalizationBecomesPermutedLayerNorm(long axis)
    {
        // NCHW with C = D: ConvNeXt's downsampling LayerNorm / LayerNorm2d, affine vectors [C, 1, 1].
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, D, 3, 5);
        b.Output("y", ChannelsFirst(b, x, axis, ConstF(b, "gamma", Kit.Rand(D, 5), D, 1, 1), ConstF(b, "beta", Kit.Rand(D, 6), D, 1, 1)));
        var g = b.Build();

        var fused = new LayerNormFusion().Run(g);

        Assert.Equal(["Permute", "LayerNorm", "Permute"], fused.Nodes.Where(n => n.Op.Name is "Permute" or "LayerNorm").Select(n => n.Op.Name));
        var permutes = fused.Nodes.Where(n => n.Op.Name == "Permute").ToArray();
        Assert.Same(x, permutes[0].Inputs[0]);
        Assert.Equal([0, 2, 3, 1], permutes[0].Attributes.Get<int[]>("perm"));
        Assert.Equal([0, 3, 1, 2], permutes[1].Attributes.Get<int[]>("perm"));
        var node = fused.Nodes.Single(n => n.Op.Name == "LayerNorm");
        Assert.Equal(3, node.Inputs.Length);
        Assert.All(node.Inputs.Skip(1), v => Assert.Equal(new Shape(D), v.Shape));

        var optimized = Optimize(g);
        Assert.Equal(["Permute", "LayerNorm", "Permute"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, RandomInputs(g, 2f));
    }

    [Fact]
    public void ChannelsFirstNormalizationOfRank3IsFusedWithOnesScale()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, D, 7);
        b.Output("y", ChannelsFirst(b, x, axis: 1));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["Permute", "LayerNorm", "Permute"], optimized.Nodes.Select(n => n.Op.Name));
        AssertOnesScale(optimized.Nodes[1]);
        AssertClose(g, optimized, RandomInputs(g, 2f));
    }

    [Fact]
    public void ChannelsFirstWeightVectorsBecomeOneDerivedWeightEach()
    {
        // Two graphs of one definition reading the same [C, 1, 1] weights share the derived [C] weights (a package stores each name once).
        var tg = new TestGraph();
        var gamma = tg.WF("norm.weight", Kit.Rand(D, 5), D, 1, 1);
        var beta = tg.WF("norm.bias", Kit.Rand(D, 6), D, 1, 1);
        ComputeGraph Graph(long h)
        {
            var b = new GraphBuilder($"g{h}", name => tg.Weights.GetValueOrDefault(name));
            var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(1, D, h, 4));
            b.Output("y", ChannelsFirst(b, x, 1, b.Weight("norm.weight"), b.Weight("norm.bias")));
            return b.Build();
        }

        var g = Graph(3);
        var first = Optimize(g);
        var second = Optimize(Graph(5));

        var a = first.Nodes.Single(n => n.Op.Name == "LayerNorm");
        var c = second.Nodes.Single(n => n.Op.Name == "LayerNorm");
        Assert.Equal(ValueKind.Weight, a.Inputs[1].Kind);
        Assert.Equal(new Shape(D), a.Inputs[1].Shape);
        Assert.NotEqual(gamma.Weight!.Name, a.Inputs[1].Weight!.Name);
        Assert.NotEqual(a.Inputs[1].Weight!.Name, a.Inputs[2].Weight!.Name);
        Assert.Same(a.Inputs[1].Weight, c.Inputs[1].Weight);
        Assert.Same(a.Inputs[2].Weight, c.Inputs[2].Weight);
        AssertClose(g, first, RandomInputs(g, 2f));
    }

    [Fact]
    public void PermutationsCancelAgainstAnNhwcRoundTrip()
    {
        // NHWC → NCHW, channels-first LayerNorm, back to NHWC (then a residual Add, so the result is no graph output, which
        // IdentityElimination keeps): TransposeSinking cancels the new permutations against the model's own.
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, 3, 5, D);
        var nchw = b.Permute(x, 0, 3, 1, 2);
        var y = ChannelsFirst(b, nchw, 1, ConstF(b, "gamma", Kit.Rand(D, 5), D, 1, 1), ConstF(b, "beta", Kit.Rand(D, 6), D, 1, 1));
        b.Output("y", b.Add(b.Permute(y, 0, 2, 3, 1), x));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["LayerNorm", "Add"], optimized.Nodes.Select(n => n.Op.Name));
        Assert.Same(x, optimized.Nodes[0].Inputs[0]);
        AssertClose(g, optimized, RandomInputs(g, 2f));
    }

    [Fact]
    public void AffineVectorAlongAnotherAxisStaysAMultiplication()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, D, 3, 5);
        b.Output("y", ChannelsFirst(b, x, 1, ConstF(b, "w", Kit.Rand(5, 5), 1, 1, 5)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(1, Count(optimized, "LayerNorm"));
        Assert.Equal(1, Count(optimized, "Mul"));
        AssertOnesScale(optimized.Nodes.Single(n => n.Op.Name == "LayerNorm"));
        AssertClose(g, optimized, RandomInputs(g, 2f));
    }

    [Fact]
    public void MeansOverDifferentAxesDoNotFuse()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, D, 4);
        b.Output("y", ChannelsFirst(b, x, 1, varianceAxis: 2));
        var g = b.Build();

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    [Fact]
    public void MeanOverTwoAxesDoesNotFuse()
    {
        // GroupNorm / InstanceNorm style: a mean over [2, 3].
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, D, 3, 5);
        var axes = Attributes.From(("mode", "mean"), ("axes", new long[] { 2, 3 }), ("keepdims", true));
        var d = b.Sub(x, b.Emit1("Reduce", [x], axes));
        var veps = b.Add(b.Emit1("Reduce", [b.Mul(d, d)], axes), Scalar(b, Eps));
        b.Output("y", b.Mul(d, b.Unary("Rsqrt", veps)));
        var g = b.Build();

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    [Fact]
    public void SymbolicNormalizedAxisDoesNotFuse()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", TestGraph.T, D);
        b.Output("y", ChannelsFirst(b, x, 0));
        var g = b.Build();

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    [Fact]
    public void RootOfTheWrongPowerDoesNotFuse()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var d = b.Sub(x, Mean(b, x));
        var veps = b.Add(Mean(b, b.Mul(d, d)), Scalar(b, Eps));
        b.Output("y", b.Mul(d, b.Binary("Pow", veps, Scalar(b, -1))));
        var g = b.Build();

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    [Fact]
    public void NegativeEpsilonDoesNotFuse()
    {
        var (g, _) = Build("sqrt-div", eps: -1e-5f);

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    [Fact]
    public void VarianceOfAnotherDifferenceDoesNotFuse()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, D);
        var y2 = tg.InF("y", 4, D);
        var d = b.Sub(x, Mean(b, x));
        var e = b.Sub(y2, Mean(b, y2));
        var veps = b.Add(Mean(b, b.Mul(e, e)), Scalar(b, Eps));
        b.Output("y", b.Mul(d, b.Unary("Rsqrt", veps)));
        var g = b.Build();

        Assert.Same(g, new LayerNormFusion().Run(g));
    }

    /// <summary>A LayerNorm without an absorbed affine Mul takes a ones scale [D] and no bias.</summary>
    private static void AssertOnesScale(Node node)
    {
        Assert.Equal(2, node.Inputs.Length);
        var scale = node.Inputs[1];
        Assert.Equal(ValueKind.Constant, scale.Kind);
        Assert.Equal(new Shape(D), scale.Shape);
        Assert.All(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(scale.ConstantData!).ToArray(), v => Assert.Equal(1f, v));
    }
}
