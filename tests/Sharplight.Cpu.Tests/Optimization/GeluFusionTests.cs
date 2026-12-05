using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>GELU written out with elementary ops (erf and tanh forms, in any grouping) becomes one Gelu / GeluTanh node.</summary>
public class GeluFusionTests
{
    private const float InvSqrt2 = 0.70710678118654752f;
    private const float Sqrt2 = 1.4142135623730951f;
    private const float Slope = 0.7978845608028654f;

    public static TheoryData<string> ExactForms => new()
    {
        "x*0.5*(1+erf(x/sqrt2))",
        "x*(0.5*(1+erf(x*invsqrt2)))",
        "0.5*x*(erf(x/sqrt2)+1)",
        "scale",
        "0.5+0.5*erf",
        "div2",
        "product-first",
    };

    public static TheoryData<string> TanhForms => new()
    {
        "pow3",
        "x*x*x",
        "scale",
        "square-times-x",
    };

    private static (ComputeGraph Graph, Value X) Exact(string form)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        Value y;
        switch (form)
        {
            case "x*0.5*(1+erf(x/sqrt2))":
                y = b.Mul(b.Mul(x, Scalar(b, 0.5f)), b.Add(b.Unary("Erf", b.Binary("Div", x, Scalar(b, Sqrt2))), Scalar(b, 1)));
                break;
            case "x*(0.5*(1+erf(x*invsqrt2)))":
                y = b.Mul(x, b.Mul(Scalar(b, 0.5f), b.Add(Scalar(b, 1), b.Unary("Erf", b.Mul(x, Scalar(b, InvSqrt2))))));
                break;
            case "0.5*x*(erf(x/sqrt2)+1)":
                y = b.Mul(b.Mul(Scalar(b, 0.5f), x), b.Add(b.Unary("Erf", b.Binary("Div", x, Scalar(b, Sqrt2))), Scalar(b, 1)));
                break;
            case "scale":
                y = b.Scale(b.Mul(x, b.Add(b.Unary("Erf", b.Scale(x, InvSqrt2)), Scalar(b, 1))), 0.5f);
                break;
            case "0.5+0.5*erf":
                y = b.Mul(x, b.Add(b.Mul(b.Unary("Erf", b.Mul(x, Scalar(b, InvSqrt2))), Scalar(b, 0.5f)), Scalar(b, 0.5f)));
                break;
            case "div2":
                y = b.Mul(x, b.Binary("Div", b.Add(Scalar(b, 1), b.Unary("Erf", b.Mul(x, Scalar(b, InvSqrt2)))), Scalar(b, 2)));
                break;
            case "product-first":
                y = b.Mul(b.Mul(x, b.Add(b.Unary("Erf", b.Mul(x, Scalar(b, InvSqrt2))), Scalar(b, 1))), Scalar(b, 0.5f));
                break;
            default:
                throw new ArgumentException(form);
        }

        b.Output("y", y);
        return (b.Build(), x);
    }

    /// <summary>GELU with an exact-form skeleton whose constants are parameters, for near misses.</summary>
    private static (ComputeGraph Graph, Value X) ExactWith(float coefficient, float divisor, float one = 1f)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var phi = b.Add(b.Unary("Erf", b.Binary("Div", x, Scalar(b, divisor))), Scalar(b, one));
        b.Output("y", b.Mul(b.Mul(x, Scalar(b, coefficient)), phi));
        return (b.Build(), x);
    }

    private static (ComputeGraph Graph, Value X) Tanh(string form, float cubic = 0.044715f, float half = 0.5f)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        Value Cube() => form switch
        {
            "pow3" or "scale" => b.Binary("Pow", x, Scalar(b, 3)),
            "x*x*x" => b.Mul(b.Mul(x, x), x),
            "square-times-x" => b.Mul(b.Unary("Square", x), x),
            _ => throw new ArgumentException(form),
        };

        var inner = b.Mul(b.Add(x, b.Mul(Cube(), Scalar(b, cubic))), Scalar(b, Slope));
        Value y = form == "scale"
            ? b.Scale(b.Mul(x, b.Add(b.Unary("Tanh", inner), Scalar(b, 1))), half)
            : b.Mul(b.Mul(Scalar(b, half), x), b.Add(Scalar(b, 1), b.Unary("Tanh", inner)));
        b.Output("y", y);
        return (b.Build(), x);
    }

    private static Dictionary<Value, float[]> Input(Value x) => new() { [x] = Kit.Rand(64, 7, 3f) };

    [Theory]
    [MemberData(nameof(ExactForms))]
    public void ExactFormBecomesGelu(string form)
    {
        var (g, x) = Exact(form);

        var fused = new GeluFusion().Run(g);

        Assert.NotSame(g, fused);
        Assert.Equal(1, Count(fused, "Gelu"));
        var gelu = fused.Nodes.Single(n => n.Op.Name == "Gelu");
        Assert.Same(x, gelu.Inputs[0]);

        var optimized = Optimize(g);
        Assert.Equal(["Gelu"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(x));
    }

    [Theory]
    [MemberData(nameof(TanhForms))]
    public void TanhFormBecomesGeluTanh(string form)
    {
        var (g, x) = Tanh(form);

        var fused = new GeluFusion().Run(g);

        Assert.NotSame(g, fused);
        Assert.Equal(1, Count(fused, "GeluTanh"));
        Assert.Equal(0, Count(fused, "Gelu"));

        var optimized = Optimize(g);
        Assert.Equal(["GeluTanh"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(x));
    }

    [Fact]
    public void GeluOfAMatMulResultKeepsTheProduct()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var h = b.MatMul(x, tg.WF("w", Kit.Rand(16 * 16, 3, 0.3f), 16, 16));
        var phi = b.Add(b.Unary("Erf", b.Mul(h, Scalar(b, InvSqrt2))), Scalar(b, 1));
        b.Output("y", b.Mul(b.Mul(h, Scalar(b, 0.5f)), phi));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["MatMul", "Gelu"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, Input(x));
    }

    [Fact]
    public void WrongHalfCoefficientDoesNotFuse()
    {
        var (g, _) = ExactWith(coefficient: 0.6f, divisor: Sqrt2);

        Assert.Same(g, new GeluFusion().Run(g));
    }

    /// <summary>fp16 / bf16 exports store √2 rounded to 16 bits (1.4140625, #1691: ViT-B/16's model_fp16.onnx): still the exact form.</summary>
    [Fact]
    public void HalfRoundedSqrt2Fuses()
    {
        var (g, x) = ExactWith(coefficient: 0.5f, divisor: (float)(Half)Sqrt2);
        Assert.Equal(1.4140625f, (float)(Half)Sqrt2);

        var fused = new GeluFusion().Run(g);

        Assert.Equal(1, Count(fused, "Gelu"));
        Assert.Same(x, fused.Nodes.Single(n => n.Op.Name == "Gelu").Inputs[0]);
    }

    /// <summary>A divisor near √2 that no 16-bit rounding gives is no GELU.</summary>
    [Fact]
    public void DivisorNearSqrt2DoesNotFuse()
    {
        var (g, _) = ExactWith(coefficient: 0.5f, divisor: 1.4150f);

        Assert.Same(g, new GeluFusion().Run(g));
    }

    [Fact]
    public void ErfOfXOverTwoDoesNotFuse()
    {
        var (g, _) = ExactWith(coefficient: 0.5f, divisor: 2f);

        Assert.Same(g, new GeluFusion().Run(g));
    }

    [Fact]
    public void OneOtherThanOneDoesNotFuse()
    {
        var (g, _) = ExactWith(coefficient: 0.5f, divisor: Sqrt2, one: 1.5f);

        Assert.Same(g, new GeluFusion().Run(g));
    }

    [Fact]
    public void ErfOfAnotherTensorDoesNotFuse()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var y = tg.InF("y", 4, 16);
        var phi = b.Add(b.Unary("Erf", b.Mul(y, Scalar(b, InvSqrt2))), Scalar(b, 1));
        b.Output("out", b.Mul(b.Mul(x, Scalar(b, 0.5f)), phi));
        var g = b.Build();

        Assert.Same(g, new GeluFusion().Run(g));
    }

    [Fact]
    public void WrongTanhCubicCoefficientDoesNotFuse()
    {
        var (g, _) = Tanh("pow3", cubic: 0.05f);

        Assert.Same(g, new GeluFusion().Run(g));
    }

    [Fact]
    public void TanhFormWithWrongHalfDoesNotFuse()
    {
        var (g, _) = Tanh("x*x*x", half: 0.4f);

        Assert.Same(g, new GeluFusion().Run(g));
    }

    [Fact]
    public void TanhFormWithSquaredXDoesNotFuse()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var inner = b.Mul(b.Add(x, b.Mul(b.Mul(x, x), Scalar(b, 0.044715f))), Scalar(b, Slope));
        b.Output("y", b.Mul(b.Mul(Scalar(b, 0.5f), x), b.Add(Scalar(b, 1), b.Unary("Tanh", inner))));
        var g = b.Build();

        Assert.Same(g, new GeluFusion().Run(g));
    }
}
