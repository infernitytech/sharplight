using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>Per-channel scales and shifts after a convolution or linear product (inference batch normalization) fold into its weight and bias.</summary>
public class BatchNormFoldingTests
{
    private const int C = 3;
    private const int O = 8;
    private const int Hw = 6;

    private static readonly Attributes ConvAttributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }));

    /// <summary>A per-channel vector as a constant or a weight with the given dims.</summary>
    private static Value Vector(TestGraph tg, string name, string kind, int seed, float offset, params long[] dims)
    {
        long count = dims.Aggregate(1L, (a, b) => a * b);
        var data = Kit.Rand((int)count, seed, 0.5f).Select(v => v + offset).ToArray();
        return kind == "weight" ? tg.WF(name, data, dims) : ConstF(tg.B, name, data, dims);
    }

    /// <summary>Conv [1, C, Hw, Hw] → [1, O, Hw, Hw] with or without bias, then Mul s / Add t per output channel.</summary>
    private static (ComputeGraph Graph, Value X) ConvNorm(string kind, bool bias, bool scale = true, bool shift = true, long[]? scaleDims = null,
        bool secondReader = false)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 1, C, Hw, Hw);
        var w = tg.WF("w", Kit.Rand(O * C * 9, 3, 0.3f), O, C, 3, 3);
        List<Value> inputs = [x, w];
        if (bias)
        {
            inputs.Add(Vector(tg, "b", kind, 4, 0, O));
        }

        var conv = b.Emit1("Conv", inputs, ConvAttributes);
        var y = conv;
        if (scale)
        {
            y = b.Mul(y, Vector(tg, "s", kind, 5, 1, scaleDims ?? [O, 1, 1]));
        }

        if (shift)
        {
            y = b.Add(Vector(tg, "t", kind, 6, 0, 1, O, 1, 1), y);
        }

        b.Output("y", y);
        if (secondReader)
        {
            b.Output("conv", conv);
        }

        return (b.Build(), x);
    }

    [Theory]
    [InlineData("constant", true)]
    [InlineData("constant", false)]
    [InlineData("weight", true)]
    [InlineData("weight", false)]
    public void ConvolutionAbsorbsScaleAndShift(string kind, bool bias)
    {
        var (g, x) = ConvNorm(kind, bias);

        var optimized = Optimize(g);

        Assert.Equal(["Conv"], optimized.Nodes.Select(n => n.Op.Name));
        Assert.Equal(3, optimized.Nodes[0].Inputs.Length);
        AssertClose(g, optimized, RandomInputs(g));
        Assert.Same(x, optimized.Nodes[0].Inputs[0]);
    }

    [Fact]
    public void ScaleAloneKeepsABiasFreeConvolution()
    {
        var (g, _) = ConvNorm("constant", bias: false, shift: false);

        var optimized = Optimize(g);

        Assert.Equal(["Conv"], optimized.Nodes.Select(n => n.Op.Name));
        Assert.Equal(2, optimized.Nodes[0].Inputs.Length);
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Fact]
    public void ShiftAloneBecomesTheBias()
    {
        var (g, _) = ConvNorm("constant", bias: true, scale: false);

        var optimized = Optimize(g);

        Assert.Equal(["Conv"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Fact]
    public void OneDimensionalConvolutionFoldsThroughItsReshape()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 1, C, 1, 10);
        var w = tg.WF("w", Kit.Rand(O * C * 3, 3, 0.3f), O, C, 1, 3);
        var conv = b.Emit1("Conv", [x, w], Attributes.From(("pads", new long[] { 0, 1, 0, 1 })));
        var y = b.Add(b.Mul(b.Reshape(conv, 1, O, 10), Vector(tg, "s", "constant", 5, 1, O, 1)), Vector(tg, "t", "constant", 6, 0, O, 1));
        b.Output("y", y);
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["Conv", "Reshape"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Theory]
    [InlineData("constant")]
    [InlineData("weight")]
    public void LinearProductAbsorbsTheScaleAcrossItsBias(string kind)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var w = tg.WF("w", Kit.Rand(O * 16, 3, 0.3f), O, 16);
        var y = b.Add(b.MatMul(x, w), Vector(tg, "b", kind, 4, 0, O));
        y = b.Add(b.Mul(y, Vector(tg, "s", kind, 5, 1, O)), Vector(tg, "t", kind, 6, 0, 1, O));
        b.Output("y", y);
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["MatMul", "Add"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, RandomInputs(g));
    }

    /// <summary>
    /// A scale after a product of f16 / bf16 weights (DINOv2's LayerScale after the attention output and fc2) stays a multiplication: folded,
    /// the weight would become an f32 copy and the product leave the f16 GEMMs (#1758). The bias is not reassociated across it either.
    /// </summary>
    [Theory]
    [InlineData("f16")]
    [InlineData("bf16")]
    public void ScaleAfterAHalfWeightProductStays(string type)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var values = Kit.Rand(O * 16, 3, 0.3f);
        var bytes = new byte[values.Length * 2];
        var halves = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < values.Length; i++)
        {
            halves[i] = type == "f16" ? BitConverter.HalfToUInt16Bits((Half)values[i]) : (ushort)(BitConverter.SingleToUInt32Bits(values[i]) >> 16);
        }

        var w = tg.W("w", Sharplight.Tensors.DataType.Get(type), new Sharplight.Tensors.Shape(O, 16), bytes);
        var y = b.Add(b.MatMul(x, w), Vector(tg, "b", "weight", 4, 0, O));
        b.Output("y", b.Mul(y, Vector(tg, "s", "weight", 5, 1, O)));
        var g = b.Build();

        Assert.Same(g, new BatchNormFolding().Run(g));
    }

    [Fact]
    public void ScaleVaryingAlongASpatialAxisStays()
    {
        var (g, _) = ConvNorm("constant", bias: true, shift: false, scaleDims: [1, 1, Hw, 1]);

        Assert.Same(g, new BatchNormFolding().Run(g));
    }

    [Fact]
    public void ConvolutionReadElsewhereStays()
    {
        var (g, _) = ConvNorm("constant", bias: true, secondReader: true);

        Assert.Same(g, new BatchNormFolding().Run(g));
    }

    /// <summary>
    /// A requantization (ONNX QLinearConv: <c>round(Conv(x, W) · m)</c> over integer values) keeps its multiplier separate: folded into
    /// the weight it changes the exact integer accumulation by f32 roundings and moves values across rounding ties (#1646).
    /// </summary>
    [Fact]
    public void RoundedScaleStays()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 1, C, Hw, Hw);
        var w = tg.WF("w", Kit.Rand(O * C * 9, 3, 0.3f), O, C, 3, 3);
        var scaled = b.Mul(b.Emit1("Conv", [x, w], ConvAttributes), Vector(tg, "s", "constant", 5, 1, O, 1, 1));
        b.Output("y", b.Emit1("Round", [scaled]));
        var g = b.Build();

        Assert.Same(g, new BatchNormFolding().Run(g));
    }

    [Fact]
    public void ComputedScaleStays()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 1, C, Hw, Hw);
        var s = tg.InF("s", O, 1, 1);
        var w = tg.WF("w", Kit.Rand(O * C * 9, 3, 0.3f), O, C, 3, 3);
        b.Output("y", b.Mul(b.Emit1("Conv", [x, w], ConvAttributes), s));
        var g = b.Build();

        Assert.Same(g, new BatchNormFolding().Run(g));
    }

    [Fact]
    public void ShiftAfterALinearProductStays()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 4, 16);
        var w = tg.WF("w", Kit.Rand(O * 16, 3, 0.3f), O, 16);
        b.Output("y", b.Add(b.MatMul(x, w), Vector(tg, "b", "constant", 4, 0, O)));
        var g = b.Build();

        Assert.Same(g, new BatchNormFolding().Run(g));
    }

    [Fact]
    public void GraphsFoldingTheSameWeightsShareTheDerivedWeight()
    {
        var tg = new TestGraph();
        tg.WF("w", Kit.Rand(O * C * 9, 3, 0.3f), O, C, 3, 3);
        tg.WF("s", Kit.Rand(O, 5, 0.5f), O, 1, 1);
        ComputeGraph Build(string name)
        {
            var b = new GraphBuilder(name, n => tg.Weights.GetValueOrDefault(n));
            var x = b.Input("x", Models.InputRole.Other, Tensors.DataType.F32, new Tensors.Shape(1, C, Hw, Hw));
            b.Output("y", b.Mul(b.Emit1("Conv", [x, b.Weight("w")], ConvAttributes), b.Weight("s")));
            return b.Build();
        }

        var first = Optimize(Build("a")).Nodes.Single(n => n.Op.Name == "Conv").Inputs[1];
        var second = Optimize(Build("b")).Nodes.Single(n => n.Op.Name == "Conv").Inputs[1];

        Assert.Same(first.Weight, second.Weight);
        Assert.DoesNotContain('+', first.Weight!.Name);
    }

    [Fact]
    public void DeformableConvolutionAbsorbsScaleAndShift()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 1, C, Hw, Hw);
        var offset = tg.InF("offset", 1, 18, Hw, Hw);
        var w = tg.WF("w", Kit.Rand(O * C * 9, 3, 0.3f), O, C, 3, 3);
        var attributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }),
            ("groups", 1L), ("offset_groups", 1L));
        var y = b.Emit1("DeformConv", [x, w, offset, Vector(tg, "b", "constant", 4, 0, O)], attributes);
        b.Output("y", b.Add(b.Mul(y, Vector(tg, "s", "weight", 5, 1, O, 1, 1)), Vector(tg, "t", "weight", 6, 0, O, 1, 1)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["DeformConv"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void TransposedConvolutionAbsorbsScaleAndShiftAlongItsSecondWeightAxis(int groups)
    {
        const int Inputs = 4;
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 1, Inputs, Hw, Hw);
        var w = tg.WF("w", Kit.Rand(Inputs * (O / groups) * 4, 3, 0.3f), Inputs, O / groups, 2, 2);
        var y = b.Emit1("ConvTranspose", [x, w, Vector(tg, "b", "weight", 4, 0, O)], Attributes.From(("strides", new long[] { 2, 2 }), ("groups", (long)groups)));
        b.Output("y", b.Add(b.Mul(y, Vector(tg, "s", "weight", 5, 1, O, 1, 1)), Vector(tg, "t", "weight", 6, 0, O, 1, 1)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["ConvTranspose"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(O)]
    public void TimeMajorConvolutionAbsorbsScaleAndShift(int groups)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 10, O);
        var w = tg.WF("w", Kit.Rand(O * (O / groups) * 3, 3, 0.3f), O, O / groups, 3);
        var y = b.Emit1("Conv1d", [x, w], Attributes.From(("pad_left", 1L), ("pad_right", 1L), ("groups", (long)groups)));
        b.Output("y", b.Add(b.Mul(y, Vector(tg, "s", "weight", 5, 1, O)), Vector(tg, "t", "weight", 6, 0, O)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["Conv1d"], optimized.Nodes.Select(n => n.Op.Name));
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Fact]
    public void SequenceConvolutionAbsorbsScaleIntoItsPermutedWeight()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", 7, C, 6);
        var w = tg.WF("w", Kit.Rand(O * C * 6, 3, 0.3f), O, C, 3, 2);
        var kernel = b.Permute(w, 0, 1, 3, 2);
        var y = b.Emit1("SequenceConv2d", [x, kernel], Attributes.From(("strides", new long[] { 1, 2 }), ("pads", new long[] { 1, 1, 1, 1 })));
        b.Output("y", b.Add(b.Mul(y, Vector(tg, "s", "weight", 5, 1, O, 1)), Vector(tg, "t", "weight", 6, 0, O, 1)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(["SequenceConv2d"], optimized.Nodes.Select(n => n.Op.Name));
        Assert.Equal(ValueKind.Weight, optimized.Nodes[0].Inputs[1].Kind);
        AssertClose(g, optimized, RandomInputs(g));
    }
}
