using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// Attention as traced exports write it beyond the basic form: the query scaled before Q·Kᵀ (or √ of the scale on each of Q and K), a
/// rank-3 product whose mask is added at rank 4, masked_fill masks (<c>Where</c>) incl. a constant causal one, and
/// <c>torch.nn.MultiheadAttention</c>'s sequence-first layout.
/// </summary>
public class AttentionExportVariantsTests
{
    private const int B = 2;
    private const int H = 2;
    private const int S = 4;
    private const int D = 16;
    private const int E = H * D;

    /// <summary>[B, S, E] → [B·H, S, D] as the exports split heads (reshape, permute, reshape).</summary>
    private static Value Heads(GraphBuilder b, Value x)
        => b.Reshape(b.Permute(b.Reshape(x, B, S, H, D), 0, 2, 1, 3), B * H, S, D);

    /// <summary>
    /// The distilbart / BART encoder form: q scaled before the product, rank-3 heads, the key-padding mask added to the scores reshaped to
    /// rank 4.
    /// </summary>
    private static ComputeGraph BartEncoder(bool mask = true)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = Heads(b, b.Mul(tg.InF("q", B, S, E), Scalar(b, 0.25f)));
        var k = Heads(b, tg.InF("k", B, S, E));
        var v = Heads(b, tg.InF("v", B, S, E));
        var scores = b.Emit1("BatchMatMul", [q, b.Permute(k, 0, 2, 1)]);
        if (mask)
        {
            scores = b.Reshape(b.Add(b.Reshape(scores, B, H, S, S), tg.InF("mask", B, 1, 1, S)), B * H, S, S);
        }

        b.Output("y", b.Emit1("BatchMatMul", [b.Emit1("Softmax", [scores]), v]));
        return b.Build();
    }

    private static void AssertFusedClose(ComputeGraph g, out Node attention)
    {
        var optimized = Optimize(g);
        Assert.Equal(1, Count(optimized, "Attention"));
        Assert.Equal(0, Count(optimized, "Softmax"));
        Assert.Equal(0, Count(optimized, "BatchMatMul"));
        Assert.Equal(0, Count(optimized, "Mul"));
        attention = optimized.Nodes.Single(n => n.Op.Name == "Attention");
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void QueryScaledBeforeTheProductWithARank4MaskFuses(bool mask)
    {
        AssertFusedClose(BartEncoder(mask), out var attention);

        Assert.Equal(0.25f, attention.Attributes.Get<float>("scale"), 6);
        Assert.Equal(mask ? 4 : 3, attention.Inputs.Length);
    }

    [Fact]
    public void ScaleSplitOverQueryAndKeyFoldsIntoTheProduct()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = b.Mul(tg.InF("q", B, S, D), Scalar(b, 0.5f));
        var k = b.Scale(tg.InF("k", B, S, D), 0.5f);
        b.Output("y", b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true))));
        var g = b.Build();

        var optimized = Optimize(g);

        var product = Assert.Single(optimized.Nodes);
        Assert.Equal("BatchMatMul", product.Op.Name);
        Assert.Equal(0.25f, product.Attributes.Get<float>("alpha"), 6);
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Fact]
    public void ScaledOperandReadElsewhereStays()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = b.Mul(tg.InF("q", B, S, D), Scalar(b, 0.5f));
        b.Output("y", b.Emit1("BatchMatMul", [q, tg.InF("k", B, S, D)], Attributes.From(("trans_b", true))));
        b.Output("q", q);
        var g = b.Build();

        Assert.Same(g, new ScaleFolding().Run(g));
    }

    /// <summary>Batch-1 attention whose scores are masked by <c>Where(cond, fill, scores)</c> with a constant [S, S] condition.</summary>
    private static ComputeGraph MaskedFill(Func<int, int, bool> masked, float fill, bool fillFirst = true)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", 1, H, S, D);
        var k = tg.InF("k", 1, H, S, D);
        var v = tg.InF("v", 1, H, S, D);
        var condition = ConstF(b, "cond", [.. Enumerable.Range(0, S * S).Select(i => masked(i / S, i % S) ? 1f : 0f)], S, S);
        var scores = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true), ("alpha", 0.25f)));
        var fillValue = Scalar(b, fill);
        scores = fillFirst ? b.Emit1("Where", [condition, fillValue, scores]) : b.Emit1("Where", [b.Unary("Not", condition), scores, fillValue]);
        b.Output("y", b.Emit1("BatchMatMul", [b.Emit1("Softmax", [scores]), v]));
        return b.Build();
    }

    [Theory]
    [InlineData(float.NegativeInfinity, true)]
    [InlineData(-3.4028235e38f, true)]
    [InlineData(-1e9f, false)]
    public void ConstantCausalMaskedFillBecomesCausalAttention(float fill, bool fillFirst)
    {
        AssertFusedClose(MaskedFill((i, j) => j > i, fill, fillFirst), out var attention);

        Assert.True(attention.Attributes.Get("causal", false));
        Assert.Equal(3, attention.Inputs.Length);
    }

    [Fact]
    public void NonCausalConstantMaskedFillIsAMaskOperand()
    {
        AssertFusedClose(MaskedFill((i, j) => j == 1 && i != 1, -1e9f), out var attention);

        Assert.False(attention.Attributes.Get("causal", true));
        Assert.Equal(4, attention.Inputs.Length);
    }

    [Fact]
    public void ComputedKeyPaddingMaskedFillFuses()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", B, H, S, D);
        var k = tg.InF("k", B, H, S, D);
        var v = tg.InF("v", B, H, S, D);
        var padding = tg.InF("padding", B, 1, 1, S);
        var scores = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true), ("alpha", 0.25f)));
        scores = b.Emit1("Where", [padding, Scalar(b, -1e9f), scores]);
        b.Output("y", b.Emit1("BatchMatMul", [b.Emit1("Softmax", [scores]), v]));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(1, Count(optimized, "Attention"));
        var inputs = RandomInputs(g);
        inputs[padding] = [0, 0, 1, 0, 0, 1, 1, 0];
        AssertClose(g, optimized, inputs);
    }

    [Fact]
    public void FillThatIsNoMaskDoesNotFuse()
    {
        var g = MaskedFill((i, j) => j > i, -1f);

        Assert.Equal(0, Count(Optimize(g), "Attention"));
    }

    /// <summary>
    /// <c>torch.nn.MultiheadAttention</c> exported: x [S, B, E] sequence first, one packed in-projection sliced into q / k / v, q scaled,
    /// heads as [S, B·H, D] transposed to [B·H, S, D], the output transposed back and projected.
    /// </summary>
    [Fact]
    public void MultiheadAttentionExportFuses()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var x = tg.InF("x", S, B, E);
        var packed = b.MatMul(x, tg.WF("in_proj_weight", Kit.Rand(3 * E * E, 5, 0.2f), 3 * E, E));
        Value Part(int index) => b.Emit1("Slice", [packed], Attributes.From(("axis", -1), ("start", (long)(index * E)), ("length", (long)E)));
        Value ToHeads(Value t) => b.Permute(b.Reshape(t, S, B * H, D), 1, 0, 2);
        var q = ToHeads(b.Mul(Part(0), Scalar(b, 0.25f)));
        var k = ToHeads(Part(1));
        var v = ToHeads(Part(2));
        var p = b.Emit1("Softmax", [b.Emit1("BatchMatMul", [q, b.Permute(k, 0, 2, 1)])]);
        var heads = b.Emit1("BatchMatMul", [p, v]);
        var merged = b.Reshape(b.Permute(heads, 1, 0, 2), S, B, E);
        b.Output("y", b.MatMul(merged, tg.WF("out_proj_weight", Kit.Rand(E * E, 6, 0.2f), E, E)));
        var g = b.Build();

        var optimized = Optimize(g);

        Assert.Equal(1, Count(optimized, "Attention"));
        Assert.Equal(0, Count(optimized, "Softmax"));
        AssertClose(g, optimized, RandomInputs(g));
    }
}
