using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>Sibling projections of one x by dense float weights become one product over the merged weight, followed by slices.</summary>
public class ProjectionMergeTests
{
    private const int K = 16;
    private static readonly int[] Rows = [8, 8, 12];
    private static readonly string[] Names = ["wq", "wk", "wv"];

    private static byte[] Encode(DataType type, float[] values)
    {
        if (type == DataType.F32)
        {
            return Bytes(values);
        }

        var bytes = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
        {
            if (type == DataType.F16)
            {
                BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), (Half)values[i]);
            }
            else
            {
                BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), (ushort)(BitConverter.SingleToUInt32Bits(values[i]) >> 16));
            }
        }

        return bytes;
    }

    private static Value Weight(TestGraph tg, string name, int rows, DataType type)
        => tg.W(name, type, new Shape(rows, K), Encode(type, Kit.Rand(rows * K, name.Length * 13 + rows, 0.3f)));

    private static Value BiasFor(TestGraph tg, string name, int rows, string kind)
        => kind == "weight" ? tg.WF("b" + name, Kit.Rand(rows, 40 + rows), rows) : ConstF(tg.B, "b" + name, Kit.Rand(rows, 40 + rows), rows);

    /// <summary>Three projections of one x [4, K] (or [2, 4, K]), each output a graph output (through an activation) and optionally biased.</summary>
    private static (ComputeGraph Graph, Value X) Qkv(DataType? type = null, string? bias = null, int biased = 3, bool rank3 = false)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = rank3 ? tg.InF("x", 2, 4, K) : tg.InF("x", 4, K);
        for (int i = 0; i < Names.Length; i++)
        {
            var y = b.MatMul(x, Weight(tg, Names[i], Rows[i], type ?? DataType.F32));
            if (bias is not null && i < biased)
            {
                y = b.Add(y, BiasFor(tg, Names[i], Rows[i], bias));
            }

            b.Output(Names[i], b.Silu(y));
        }

        return (b.Build(), x);
    }

    private static Dictionary<Value, float[]> Input(Value x) => new() { [x] = Kit.Rand((int)x.Shape.Elements(), 3) };

    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("bf16")]
    public void SiblingProjectionsBecomeOneProduct(string type)
    {
        var dataType = type == "f32" ? DataType.F32 : type == "f16" ? DataType.F16 : DataType.BF16;
        var (g, x) = Qkv(dataType);

        var merged = new ProjectionMerge().Run(g);

        Assert.NotSame(g, merged);
        var product = merged.Nodes.Single(n => n.Op.Name == "MatMul");
        Assert.Equal(new Shape(28, K), product.Inputs[1].Shape);
        Assert.Equal(dataType, product.Inputs[1].Type);
        Assert.Equal("wq+wk+wv", product.Inputs[1].Weight!.Name);
        Assert.Equal(3, Count(merged, "Slice"));
        var slices = merged.Nodes.Where(n => n.Op.Name == "Slice").ToList();
        Assert.Equal([0L, 8L, 16L], slices.Select(s => s.Attributes.Get("start", -1L)));
        Assert.Equal([8L, 8L, 12L], slices.Select(s => s.Attributes.Get("length", -1L)));

        var optimized = Optimize(g);
        Assert.Equal(1, Count(optimized, "MatMul"));
        AssertClose(g, optimized, Input(x), 1e-5);
    }

    [Fact]
    public void RankThreeActivationsAreMerged()
    {
        var (g, x) = Qkv(rank3: true);

        var optimized = Optimize(g);

        Assert.Equal(1, Count(optimized, "MatMul"));
        AssertClose(g, optimized, Input(x), 1e-5);
    }

    [Theory]
    [InlineData("constant")]
    [InlineData("weight")]
    public void BiasAddsAreMergedToo(string bias)
    {
        var (g, x) = Qkv(bias: bias);

        var merged = new ProjectionMerge().Run(g);

        // The members' products are dead now (the slices take the Adds' place); dead-node elimination removes them.
        Assert.Equal(1, merged.Nodes.Count(n => n.Op.Name == "MatMul" && n.Inputs[1].Shape[0].Fixed == 28));
        Assert.Equal(1, Count(merged, "Add"));
        Assert.Equal(3, Count(merged, "Slice"));
        var add = merged.Nodes.Single(n => n.Op.Name == "Add");
        Assert.Equal(new Shape(28), add.Inputs.Single(v => v.Kind != ValueKind.Intermediate).Shape);

        var optimized = Optimize(g);
        Assert.Equal(1, Count(optimized, "MatMul"));
        Assert.Equal(1, Count(optimized, "Add"));
        AssertClose(g, optimized, Input(x), 1e-5);
    }

    [Fact]
    public void BiasesOfOnlySomeMembersStayApart()
    {
        var (g, x) = Qkv(bias: "constant", biased: 2);

        var merged = new ProjectionMerge().Run(g);

        Assert.Equal(1, Count(merged, "MatMul"));
        Assert.Equal(2, Count(merged, "Add"));
        AssertClose(g, merged, Input(x), 1e-5);
    }

    [Fact]
    public void OnlyTheSiblingsOfOneActivationAreMerged()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, K);
        var y = tg.InF("y", 4, K);
        b.Output("a", b.Silu(b.MatMul(x, Weight(tg, "wa", 8, DataType.F32))));
        b.Output("b", b.Silu(b.MatMul(x, Weight(tg, "wb", 8, DataType.F32))));
        b.Output("c", b.Silu(b.MatMul(y, Weight(tg, "wc", 8, DataType.F32))));
        var g = b.Build();

        var merged = new ProjectionMerge().Run(g);

        Assert.Equal(2, Count(merged, "MatMul"));
        Assert.Equal(2, Count(merged, "Slice"));
        AssertClose(g, merged, RandomInputs(g), 1e-5);
    }

    [Fact]
    public void SingleProjectionIsKept()
    {
        var tg = new TestGraph();
        var x = tg.InF("x", 4, K);
        tg.B.Output("a", tg.B.Silu(tg.B.MatMul(x, Weight(tg, "wa", 8, DataType.F32))));
        var g = tg.B.Build();

        Assert.Same(g, new ProjectionMerge().Run(g));
    }

    [Fact]
    public void ProjectionsOfDifferentActivationsAreKept()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, K);
        var y = tg.InF("y", 4, K);
        b.Output("a", b.Silu(b.MatMul(x, Weight(tg, "wa", 8, DataType.F32))));
        b.Output("b", b.Silu(b.MatMul(y, Weight(tg, "wb", 8, DataType.F32))));
        var g = b.Build();

        Assert.Same(g, new ProjectionMerge().Run(g));
    }

    [Fact]
    public void ProjectionThatIsAGraphOutputKeepsTheGroupApart()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, K);
        b.Output("a", b.MatMul(x, Weight(tg, "wa", 8, DataType.F32)));
        b.Output("b", b.Silu(b.MatMul(x, Weight(tg, "wb", 8, DataType.F32))));
        var g = b.Build();

        Assert.Same(g, new ProjectionMerge().Run(g));
    }

    [Fact]
    public void WeightsOfDifferentTypesAreNotMerged()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, K);
        b.Output("a", b.Silu(b.MatMul(x, Weight(tg, "wa", 8, DataType.F32))));
        b.Output("b", b.Silu(b.MatMul(x, Weight(tg, "wb", 8, DataType.F16))));
        var g = b.Build();

        Assert.Same(g, new ProjectionMerge().Run(g));
    }

    [Fact]
    public void QuantizedWeightsAreNotMerged()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 32);
        Value Quantized(string name) => tg.W(name, DataType.Q8_0, new Shape(8, 32), new byte[8 * 34]);
        b.Output("a", b.Silu(b.MatMul(x, Quantized("qa"))));
        b.Output("b", b.Silu(b.MatMul(x, Quantized("qb"))));
        var g = b.Build();

        Assert.Same(g, new ProjectionMerge().Run(g));
    }

    [Fact]
    public void ProjectionsOfAnotherOpAreNotMerged()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, K);
        b.Output("a", b.Silu(b.Mul(x, ConstF(b, "c1", Kit.Rand(K, 1), K))));
        b.Output("b", b.Silu(b.Mul(x, ConstF(b, "c2", Kit.Rand(K, 2), K))));
        var g = b.Build();

        Assert.Same(g, new ProjectionMerge().Run(g));
    }

    [Fact]
    public void RequiresAStatelessModel() => Assert.True(((IGraphPass)new ProjectionMerge()).RequiresStatelessModel);
}
