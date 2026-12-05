using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>A constant scale of a BatchMatMul result is folded into the product's alpha.</summary>
public class ScaleFoldingTests
{
    private const int S = 4;
    private const int D = 16;

    public static TheoryData<string, float> Forms => new()
    {
        { "mul", 0.25f },
        { "mul-const-first", 0.25f },
        { "div", 4f },
        { "scale", 0.25f },
        { "scalar-shape", 0.25f },
    };

    private static (ComputeGraph Graph, Value Q, Value K) Scaled(string form, float constant, float alpha = 1f, bool secondReader = false, bool transB = true)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", 2, S, D);
        var k = tg.InF("k", 2, transB ? S : D, transB ? D : S);
        var product = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", transB), ("alpha", alpha)));
        Value y = form switch
        {
            "mul" => b.Mul(product, Scalar(b, constant)),
            "mul-const-first" => b.Mul(Scalar(b, constant), product),
            "div" => b.Binary("Div", product, Scalar(b, constant)),
            "scale" => b.Scale(product, constant),
            "scalar-shape" => b.Mul(product, ConstF(b, "c", [constant], 1, 1, 1)),
            "scale-bias" => b.Scale(product, constant, 0.5f),
            "reciprocal-division" => b.Binary("Div", Scalar(b, constant), product),
            "vector" => b.Mul(product, ConstF(b, "v", [constant, constant, constant, constant], S)),
            "zero" => b.Mul(product, Scalar(b, 0)),
            _ => throw new ArgumentException(form),
        };

        b.Output("y", y);
        if (secondReader)
        {
            b.Output("raw", product);
        }

        return (b.Build(), q, k);
    }

    private static Dictionary<Value, float[]> Input(Value q, Value k) => new() { [q] = Kit.Rand(2 * S * D, 1), [k] = Kit.Rand(2 * S * D, 2) };

    [Theory]
    [MemberData(nameof(Forms))]
    public void ScaleBecomesAlpha(string form, float constant)
    {
        var (g, q, k) = Scaled(form, constant);

        var folded = new ScaleFolding().Run(g);

        Assert.NotSame(g, folded);
        var product = folded.Nodes.Single(n => n.Op.Name == "BatchMatMul" && ReferenceEquals(n, folded.Outputs["y"].Producer));
        Assert.Equal(0.25f, product.Attributes.Get("alpha", 1f), 6);
        Assert.True(product.Attributes.Get("trans_b", false));

        var optimized = Optimize(g);
        Assert.Equal(["BatchMatMul"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(q, k));
    }

    [Fact]
    public void ScaleMultipliesTheProductsOwnAlpha()
    {
        var (g, q, k) = Scaled("mul", 0.5f, alpha: 3f, transB: false);

        var optimized = Optimize(g);

        var product = Assert.Single(optimized.Nodes);
        Assert.Equal(1.5f, product.Attributes.Get("alpha", 1f), 6);
        Assert.False(product.Attributes.Get("trans_b", false));
        AssertClose(g, optimized, Input(q, k));
    }

    [Fact]
    public void ChainedScalesFoldIntoOneAlpha()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", 2, S, D);
        var k = tg.InF("k", 2, S, D);
        var product = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true)));
        b.Output("y", b.Mul(b.Binary("Div", product, Scalar(b, 4)), Scalar(b, 3)));
        var g = b.Build();

        var optimized = Optimize(g);

        var node = Assert.Single(optimized.Nodes);
        Assert.Equal(0.75f, node.Attributes.Get("alpha", 1f), 6);
        AssertClose(g, optimized, Input(q, k));
    }

    [Fact]
    public void ProductWithASecondReaderIsNotFolded()
    {
        var (g, _, _) = Scaled("mul", 0.25f, secondReader: true);

        Assert.Same(g, new ScaleFolding().Run(g));
    }

    [Theory]
    [InlineData("vector")]
    [InlineData("scale-bias")]
    [InlineData("reciprocal-division")]
    [InlineData("zero")]
    public void OtherScalingsAreNotFolded(string form)
    {
        var (g, _, _) = Scaled(form, 0.25f);

        Assert.Same(g, new ScaleFolding().Run(g));
    }

    [Fact]
    public void ScaleOfAnotherOpIsNotFolded()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 2, S, D);
        b.Output("y", b.Mul(b.Unary("Exp", x), Scalar(b, 0.5f)));
        var g = b.Build();

        Assert.Same(g, new ScaleFolding().Run(g));
    }
}
