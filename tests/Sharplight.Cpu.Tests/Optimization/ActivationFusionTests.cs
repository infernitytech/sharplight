using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>SiLU, HardSwish and Mish written out with elementary ops become one unary node.</summary>
public class ActivationFusionTests
{
    public static TheoryData<string, string> Forms => new()
    {
        { "silu-mul", "Silu" },
        { "silu-sigmoid-first", "Silu" },
        { "silu-div-exp", "Silu" },
        { "silu-div-exp-scale", "Silu" },
        { "hardswish-op", "HardSwish" },
        { "hardswish-clip-div", "HardSwish" },
        { "hardswish-clip-mul", "HardSwish" },
        { "hardswish-clip-scale", "HardSwish" },
        { "hardswish-clip-first", "HardSwish" },
        { "hardswish-min-max", "HardSwish" },
        { "hardswish-min-relu", "HardSwish" },
        { "hardswish-max-min", "HardSwish" },
        { "hardswish-sigmoid-form", "HardSwish" },
        { "mish-softplus", "Mish" },
        { "mish-log-exp", "Mish" },
        { "mish-log-exp-first", "Mish" },
    };

    private static Value Clip(GraphBuilder b, Value x, float min, float max)
        => b.Emit1("Clip", [x], Attributes.From(("min", min), ("max", max)));

    private static Value Plus3(GraphBuilder b, Value x) => b.Add(x, Scalar(b, 3));

    /// <summary>Builds the activation of x [4, 16] in the given form.</summary>
    private static (ComputeGraph Graph, Value X) Build(string form, Func<GraphBuilder, Value, Value, Value>? custom = null)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var other = tg.InF("other", 4, 16);
        Value y;
        if (custom is not null)
        {
            y = custom(b, x, other);
        }
        else
        {
            y = form switch
            {
                "silu-mul" => b.Mul(x, b.Unary("Sigmoid", x)),
                "silu-sigmoid-first" => b.Mul(b.Unary("Sigmoid", x), x),
                "silu-div-exp" => b.Binary("Div", x, b.Add(Scalar(b, 1), b.Unary("Exp", b.Unary("Neg", x)))),
                "silu-div-exp-scale" => b.Binary("Div", x, b.Scale(b.Unary("Exp", b.Scale(x, -1)), 1, 1)),
                "hardswish-op" => b.Mul(x, b.Emit1("HardSigmoid", [x], Attributes.From(("alpha", 1f / 6), ("beta", 0.5f)))),
                "hardswish-clip-div" => b.Binary("Div", b.Mul(x, Clip(b, Plus3(b, x), 0, 6)), Scalar(b, 6)),
                "hardswish-clip-mul" => b.Mul(b.Mul(x, Clip(b, Plus3(b, x), 0, 6)), Scalar(b, 1f / 6)),
                "hardswish-clip-scale" => b.Scale(b.Mul(x, Clip(b, Plus3(b, x), 0, 6)), 1f / 6),
                "hardswish-clip-first" => b.Mul(b.Binary("Div", Clip(b, Plus3(b, x), 0, 6), Scalar(b, 6)), x),
                "hardswish-min-max" => b.Binary("Div", b.Mul(x, b.Binary("Min", b.Binary("Max", Plus3(b, x), Scalar(b, 0)), Scalar(b, 6))), Scalar(b, 6)),
                "hardswish-min-relu" => b.Binary("Div", b.Mul(x, b.Binary("Min", b.Unary("Relu", Plus3(b, x)), Scalar(b, 6))), Scalar(b, 6)),
                "hardswish-max-min" => b.Binary("Div", b.Mul(x, b.Binary("Max", b.Binary("Min", Plus3(b, x), Scalar(b, 6)), Scalar(b, 0))), Scalar(b, 6)),
                "hardswish-sigmoid-form" => b.Mul(x, Clip(b, b.Scale(x, 1f / 6, 0.5f), 0, 1)),
                "mish-softplus" => b.Mul(x, b.Unary("Tanh", b.Unary("Softplus", x))),
                "mish-log-exp" => b.Mul(x, b.Unary("Tanh", b.Unary("Log", b.Add(Scalar(b, 1), b.Unary("Exp", x))))),
                "mish-log-exp-first" => b.Mul(b.Unary("Tanh", b.Unary("Log", b.Add(b.Unary("Exp", x), Scalar(b, 1)))), x),
                _ => throw new ArgumentException(form),
            };
        }

        b.Output("y", y);
        return (b.Build(), x);
    }

    private static Dictionary<Value, float[]> Input(ComputeGraph g)
        => g.Inputs.ToDictionary(v => v, v => Kit.Rand(4 * 16, v.Name.Length + 3, 4f));

    [Theory]
    [MemberData(nameof(Forms))]
    public void ActivationBecomesOneNode(string form, string op)
    {
        var (g, x) = Build(form);

        var fused = new ActivationFusion().Run(g);

        Assert.NotSame(g, fused);
        var node = fused.Nodes.Single(n => n.Op.Name == op);
        Assert.Same(x, node.Inputs[0]);

        var optimized = Optimize(g);
        Assert.Equal([op], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(g));
    }

    [Fact]
    public void GatedProductKeepsAProductOfSiluAndTheGate()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var a = tg.InF("a", 4, 16);
        var gate = tg.InF("gate", 4, 16);
        b.Output("y", b.Mul(b.Mul(a, b.Unary("Sigmoid", a)), gate));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["Silu", "Mul"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(g));
    }

    public static TheoryData<string> NearMisses => new()
    {
        "sigmoid-of-other",
        "scaled-silu",
        "hardsigmoid-default-alpha",
        "hardsigmoid-other-beta",
        "clip-wrong-offset",
        "clip-wrong-divisor",
        "clip-nonzero-min",
        "clip-of-other",
        "softplus-of-other",
        "tanh-log-exp-of-other",
        "log-one-minus-exp",
        "div-exp-positive",
        "div-exp-wrong-offset",
        "mul-by-other",
    };

    [Theory]
    [MemberData(nameof(NearMisses))]
    public void NearMissIsLeftAlone(string miss)
    {
        var (g, _) = Build(miss, (b, x, o) => miss switch
        {
            "sigmoid-of-other" => b.Mul(x, b.Unary("Sigmoid", o)),
            "scaled-silu" => b.Mul(x, b.Scale(b.Unary("Sigmoid", x), 2)),
            "hardsigmoid-default-alpha" => b.Mul(x, b.Unary("HardSigmoid", x)),
            "hardsigmoid-other-beta" => b.Mul(x, b.Emit1("HardSigmoid", [x], Attributes.From(("alpha", 1f / 6), ("beta", 0.4f)))),
            "clip-wrong-offset" => b.Binary("Div", b.Mul(x, Clip(b, b.Add(x, Scalar(b, 2)), 0, 6)), Scalar(b, 6)),
            "clip-wrong-divisor" => b.Binary("Div", b.Mul(x, Clip(b, Plus3(b, x), 0, 6)), Scalar(b, 5)),
            "clip-nonzero-min" => b.Binary("Div", b.Mul(x, Clip(b, Plus3(b, x), -1, 6)), Scalar(b, 6)),
            "clip-of-other" => b.Binary("Div", b.Mul(x, Clip(b, Plus3(b, o), 0, 6)), Scalar(b, 6)),
            "softplus-of-other" => b.Mul(x, b.Unary("Tanh", b.Unary("Softplus", o))),
            "tanh-log-exp-of-other" => b.Mul(x, b.Unary("Tanh", b.Unary("Log", b.Add(Scalar(b, 1), b.Unary("Exp", o))))),
            "log-one-minus-exp" => b.Mul(x, b.Unary("Tanh", b.Unary("Log", b.Binary("Sub", Scalar(b, 1), b.Unary("Exp", x))))),
            "div-exp-positive" => b.Binary("Div", x, b.Add(Scalar(b, 1), b.Unary("Exp", x))),
            "div-exp-wrong-offset" => b.Binary("Div", x, b.Add(Scalar(b, 2), b.Unary("Exp", b.Unary("Neg", x)))),
            "mul-by-other" => b.Mul(x, o),
            _ => throw new ArgumentException(miss),
        });

        var fused = new ActivationFusion().Run(g);

        Assert.Same(g, fused);
    }
}
