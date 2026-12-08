using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>Attention written out as BatchMatMul, Softmax and BatchMatMul becomes one Attention node.</summary>
public class AttentionFusionTests
{
    private const int H = 2;
    private const int S = 4;
    private const int T = 6;

    /// <summary>Rank-4 attention [B, H, S, D] over keys [B, H, T, D]; <paramref name="mask"/> names the mask shape (or null).</summary>
    private static ComputeGraph Rank4(
        string? mask = null, int batch = 2, bool transB = true, float alpha = 1f, float softmaxScale = 1f, bool log = false,
        bool probabilitiesOutput = false, int d = 16, int dv = 16, bool constantValues = false, float valueAlpha = 1f)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", batch, H, S, d);
        var k = transB ? tg.InF("k", batch, H, T, d) : tg.InF("k", batch, H, d, T);
        var v = constantValues ? ConstF(b, "v", Kit.Rand(batch * H * T * dv, 9), batch, H, T, dv) : tg.InF("v", batch, H, T, dv);
        Value scores = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", transB), ("alpha", alpha)));
        if (mask is not null)
        {
            scores = b.Add(scores, Mask(tg, mask, batch));
        }

        var p = b.Emit1("Softmax", [scores], Attributes.From(("scale", softmaxScale), ("log", log)));
        b.Output("y", b.Emit1("BatchMatMul", [p, v], Attributes.From(("alpha", valueAlpha))));
        if (probabilitiesOutput)
        {
            b.Output("p", p);
        }

        return b.Build();
    }

    private static Value MaskInput(TestGraph tg, params Dim[] dims) => tg.InF("mask", dims);

    private static Value Mask(TestGraph tg, string kind, int batch) => kind switch
    {
        "key" => MaskInput(tg, batch, 1, 1, T),
        "key-tiled" => tg.B.Emit1("Tile", [MaskInput(tg, batch, 1, 1, T)], Attributes.From(("repeats", new long[] { 1, H, 1, 1 }))),
        "s-t" => MaskInput(tg, S, T),
        "full" => MaskInput(tg, batch, H, S, T),
        "batch-s-t" => MaskInput(tg, batch, 1, S, T),
        "per-head" => MaskInput(tg, batch, H, 1, T),
        _ => throw new ArgumentException(kind),
    };

    /// <summary>Rank-3 attention [B·H, S, D]; reshaped from rank-4 inputs when <paramref name="reshaped"/>.</summary>
    private static ComputeGraph Rank3(bool reshaped, bool transB, string? mask = null)
    {
        const int B = 2;
        const int D = 16;
        var tg = new TestGraph();
        var b = tg.B;
        Value Heads(string name, long rows, long cols)
        {
            if (!reshaped)
            {
                return tg.InF(name, B * H, rows, cols);
            }

            return b.Reshape(tg.InF(name, B, H, rows, cols), B * H, rows, cols);
        }

        var q = Heads("q", S, D);
        var k = transB ? Heads("k", T, D) : Heads("k", D, T);
        var v = Heads("v", T, D);
        Value scores = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", transB), ("alpha", 0.25f)));
        if (mask is not null)
        {
            scores = b.Add(scores, tg.InF("mask", B * H, 1, T));
        }

        b.Output("y", b.Emit1("BatchMatMul", [b.Emit1("Softmax", [scores]), v]));
        return b.Build();
    }

    /// <summary>Grouped-query attention: q [B, Hq, S, D] folded to [B, Hkv, G·S, D] over keys [B, Hkv, T, D].</summary>
    private static ComputeGraph Grouped(string? mask)
    {
        const int B = 2;
        const int Hq = 4;
        const int Hkv = 2;
        const int G = Hq / Hkv;
        const int D = 16;
        var tg = new TestGraph();
        var b = tg.B;
        var q = b.Reshape(tg.InF("q", B, Hq, S, D), B, Hkv, G * S, D);
        var k = tg.InF("k", B, Hkv, T, D);
        var v = tg.InF("v", B, Hkv, T, D);
        Value scores = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true), ("alpha", 0.25f)));
        scores = b.Reshape(scores, B, Hq, S, T);
        if (mask is not null)
        {
            scores = b.Add(scores, tg.InF("mask", B, 1, 1, T));
        }

        var p = b.Reshape(b.Emit1("Softmax", [scores]), B, Hkv, G * S, T);
        b.Output("y", b.Emit1("BatchMatMul", [p, v]));
        return b.Build();
    }

    private static void AssertFused(ComputeGraph g)
    {
        var fused = new AttentionFusion().Run(g);
        Assert.NotSame(g, fused);
        Assert.Equal(1, Count(fused, "Attention"));

        var optimized = Optimize(g);
        Assert.Equal(1, Count(optimized, "Attention"));
        Assert.Equal(0, Count(optimized, "Softmax"));
        Assert.Equal(0, Count(optimized, "BatchMatMul"));
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Theory]
    [InlineData(true, 0.25f)]
    [InlineData(false, 0.25f)]
    [InlineData(true, 1f)]
    public void Rank4AttentionBecomesAttention(bool transB, float alpha) => AssertFused(Rank4(transB: transB, alpha: alpha));

    [Fact]
    public void SoftmaxScaleIsTheAttentionScale() => AssertFused(Rank4(softmaxScale: 0.25f));

    [Theory]
    [InlineData("key")]
    [InlineData("key-tiled")]
    public void KeyPaddingMaskIsAbsorbed(string mask) => AssertFused(Rank4(mask, alpha: 0.25f));

    [Fact]
    public void KeyPaddingMaskOfBatchOneIsAbsorbed() => AssertFused(Rank4("key", batch: 1, alpha: 0.25f));

    [Fact]
    public void SequenceMaskOfBatchOneIsAbsorbed() => AssertFused(Rank4("s-t", batch: 1, alpha: 0.25f));

    [Fact]
    public void BatchOneWithoutMaskBecomesAttention() => AssertFused(Rank4(batch: 1, alpha: 0.25f));

    [Fact]
    public void ValueDimensionDifferentFromTheKeyDimensionIsSupported() => AssertFused(Rank4(dv: 24, alpha: 0.25f));

    [Theory]
    [InlineData(false, true)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void Rank3AttentionBecomesAttention(bool reshaped, bool transB) => AssertFused(Rank3(reshaped, transB));

    [Fact]
    public void GroupedQueryAttentionBecomesAttention() => AssertFused(Grouped(null));

    [Fact]
    public void GroupedQueryAttentionWithKeyMaskBecomesAttention() => AssertFused(Grouped("key"));

    [Fact]
    public void ScaleFoldedByThePipelineEnablesTheFusion()
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", 2, H, S, 16);
        var k = tg.InF("k", 2, H, T, 16);
        var v = tg.InF("v", 2, H, T, 16);
        var scores = b.Binary("Div", b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true))), Scalar(b, 4));
        b.Output("y", b.Emit1("BatchMatMul", [b.Emit1("Softmax", [scores]), v]));
        var g = b.Build();

        Assert.Same(g, new AttentionFusion().Run(g));
        var optimized = Optimize(g);

        Assert.Equal(["Attention"], optimized.Nodes.Select(n => n.Op.Name).Where(n => n is "Attention" or "Softmax" or "BatchMatMul" or "Div"));
        AssertClose(g, optimized, RandomInputs(g));
    }

    [Fact]
    public void LogSoftmaxDoesNotFuse()
    {
        var g = Rank4(log: true);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    [Fact]
    public void ProbabilitiesThatAreAlsoAnOutputDoNotFuse()
    {
        var g = Rank4(probabilitiesOutput: true);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    [Theory]
    [InlineData(12, 16)]
    [InlineData(16, 12)]
    public void DimensionsThatAreNoMultipleOfEightDoNotFuse(int d, int dv)
    {
        var g = Rank4(d: d, dv: dv);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    /// <summary>
    /// Per-query masks at batch 2 (#1569): one per batch entry [B, 1, S, T] or one for every entry [S, T] become the batched form's
    /// per-sequence [B·S, T] mask.
    /// </summary>
    [Theory]
    [InlineData("batch-s-t")]
    [InlineData("s-t")]
    public void PerQueryMaskOfALargerBatchIsAbsorbed(string mask) => AssertFused(Rank4(mask, batch: 2, alpha: 0.25f));

    [Theory]
    [InlineData("full", 2)]
    [InlineData("per-head", 2)]
    public void MasksOfUnsupportedShapeDoNotFuse(string mask, int batch)
    {
        var g = Rank4(mask, batch);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    [Fact]
    public void MaskTogetherWithSoftmaxScaleDoesNotFuse()
    {
        var g = Rank4("key", softmaxScale: 0.5f);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    [Fact]
    public void Rank3AttentionWithMaskDoesNotFuse()
    {
        var g = Rank3(reshaped: false, transB: true, mask: "key");

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    [Fact]
    public void ConstantValuesDoNotFuse()
    {
        var g = Rank4(constantValues: true);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    [Fact]
    public void ScaledValueProductDoesNotFuse()
    {
        var g = Rank4(valueAlpha: 2f);

        Assert.Same(g, new AttentionFusion().Run(g));
    }
}
