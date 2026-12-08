using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// Attention exports whose scores carry more than a mask (#1550): T5's per-head relative position bias [1, H, S, S] becomes the fused op's
/// <c>position_bias</c>, DeBERTa's c2p / p2c gathers become its disentangled bias.
/// </summary>
public class AttentionBiasFusionTests
{
    private const int H = 2;
    private const int S = 8;
    private const int D = 16;
    private const int Span = 3;   // relative columns 0 .. 2 · Span − 1

    // ---- T5: per-head distance bias ------------------------------------------------------------------------------------------------------

    /// <summary>A per-head bias [1, H, S, S]: head h's value at key − query distance d is table[h, clamp(d, −3, 3)] (T5's buckets).</summary>
    private static float[] DistanceBias(bool toeplitz = true)
    {
        var table = Kit.Rand(H * 7, 31);
        var noise = Kit.Rand(H * S * S, 32);
        var values = new float[H * S * S];
        for (int h = 0; h < H; h++)
        {
            for (int i = 0; i < S; i++)
            {
                for (int j = 0; j < S; j++)
                {
                    int index = (h * S + i) * S + j;
                    values[index] = toeplitz ? table[h * 7 + Math.Clamp(j - i, -3, 3) + 3] : noise[index];
                }
            }
        }

        return values;
    }

    /// <summary>T5 encoder self-attention: scores Q·Kᵀ (no scale) + (bias + key mask), at batch <paramref name="batch"/>.</summary>
    private static ComputeGraph T5(bool keyMask = true, bool weight = false, bool toeplitz = true, int batch = 1, bool runtimeBias = false)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var q = tg.InF("q", batch, H, S, D);
        var k = tg.InF("k", batch, H, S, D);
        var v = tg.InF("v", batch, H, S, D);
        Value bias = runtimeBias ? tg.InF("bias", 1, H, S, S)
            : weight ? tg.WF("position_bias", DistanceBias(toeplitz), 1, H, S, S) : ConstF(b, "position_bias", DistanceBias(toeplitz), 1, H, S, S);
        if (keyMask)
        {
            bias = b.Add(bias, tg.InF("mask", batch, 1, 1, S));
        }

        var scores = b.Add(b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true))), bias);
        b.Output("y", b.Emit1("BatchMatMul", [b.Emit1("Softmax", [scores]), v]));
        return b.Build();
    }

    private static Node AssertFused(ComputeGraph g)
    {
        var optimized = Optimize(g);
        Assert.Equal(1, Count(optimized, "Attention"));
        Assert.Equal(0, Count(optimized, "Softmax"));
        AssertClose(g, optimized, RandomInputs(g));
        return optimized.Nodes.Single(n => n.Op.Name == "Attention");
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void PerHeadDistanceBiasBecomesThePositionBias(bool keyMask, bool weight)
    {
        var attention = AssertFused(T5(keyMask, weight));

        // Distances beyond ±3 share the bucket of ±3: the smallest range that reproduces the bias.
        Assert.Equal(3, attention.Attributes.Get("position_bias_range", 0));
        Assert.Equal(H * 7, attention.Attributes.Get<float[]>("position_bias").Length);
        Assert.Equal(keyMask ? 4 : 3, attention.Inputs.Length);
    }

    [Fact]
    public void PerHeadBiasThatIsNoFunctionOfTheDistanceDoesNotFuse()
    {
        var g = T5(toeplitz: false);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    [Theory]
    [InlineData(2, true)]
    [InlineData(3, false)]
    public void PerHeadDistanceBiasOfALargerBatchBecomesThePositionBias(int batch, bool keyMask)
    {
        // The batched form measures the distances within each sequence (#1569).
        var attention = AssertFused(T5(keyMask, batch: batch));

        Assert.Equal(S, BatchedAttention.SequenceRows(attention));
        Assert.Equal(3, attention.Attributes.Get("position_bias_range", 0));
    }

    [Fact]
    public void PerHeadBiasComputedAtRunTimeDoesNotFuse()
    {
        var g = T5(runtimeBias: true);

        Assert.Same(g, new AttentionFusion().Run(g));
    }

    // ---- DeBERTa: disentangled attention -------------------------------------------------------------------------------------------------

    /// <summary>The gather index [H, S, S] of DeBERTa's c2p term (entry [i, j] = clamp(i − j + span)) or, transposed, of its p2c term.</summary>
    private static int[] Columns(bool transposed, int span = Span, bool distance = true)
    {
        var values = new int[H * S * S];
        var noise = new Random(5);
        for (int h = 0; h < H; h++)
        {
            for (int a = 0; a < S; a++)
            {
                for (int c = 0; c < S; c++)
                {
                    int d = transposed ? c - a : a - c;
                    values[(h * S + a) * S + c] = distance ? Math.Clamp(d + span, 0, 2 * span - 1) : noise.Next(2 * span);
                }
            }
        }

        return values;
    }

    /// <summary>What a DeBERTa-v2 export's attention variant looks like (see <see cref="Deberta"/>).</summary>
    private sealed record DebertaForm(
        bool C2p = true, bool P2c = true, bool Fill = true, bool ZeroFill = true, bool ConstantCondition = false, bool TransposeP2c = true,
        bool DistanceIndex = true, int P2cSpan = Span, bool C2pOfOtherRows = false, bool OtherZeroCondition = false, int Batch = 1);

    /// <summary>
    /// transformers' DisentangledSelfAttention as exported to ONNX: rank-3 heads [B·H, S, D] (the relative tables repeated per batch entry), scores Q·Kᵀ · α plus c2p =
    /// GatherElements(Q · Krᵀ, c2p index) / c and p2c = GatherElements(K · Qrᵀ, p2c index)ᵀ / c, reshaped to [1, H, S, S], then XSoftmax: a fill
    /// of finfo.min where the condition holds, Softmax, and the probabilities zeroed there.
    /// </summary>
    private static ComputeGraph Deberta(DebertaForm f)
    {
        var tg = new TestGraph();
        var b = tg.B;
        int bh = f.Batch * H;
        Value Heads(string name) => b.Reshape(tg.InF(name, f.Batch, H, S, D), bh, S, D);
        int[] Index(int[] perHead) => [.. Enumerable.Repeat(perHead, f.Batch).SelectMany(x => x)];
        var q = Heads("q");
        var k = Heads("k");
        var v = Heads("v");
        var relativeKeys = tg.InF("relative_keys", bh, 2 * Span, D);
        var relativeQueries = tg.InF("relative_queries", bh, 2 * f.P2cSpan, D);
        var c = Scalar(b, 4.9f);
        Value scores = b.Emit1("BatchMatMul", [q, k], Attributes.From(("trans_b", true), ("alpha", 0.12f)));
        Value relative = Scalar(b, 0f);
        if (f.C2p)
        {
            var rows = f.C2pOfOtherRows ? Heads("other") : q;
            var c2p = b.Emit1("GatherElements", [b.Emit1("BatchMatMul", [rows, relativeKeys], Attributes.From(("trans_b", true))),
                ConstI(b, "c2p_index", Index(Columns(false, Span, f.DistanceIndex)), bh, S, S)], Attributes.From(("axis", -1)));
            relative = b.Add(b.Binary("Div", c2p, c), relative);
        }

        if (f.P2c)
        {
            Value p2c = b.Emit1("GatherElements", [b.Emit1("BatchMatMul", [k, relativeQueries], Attributes.From(("trans_b", true))),
                ConstI(b, "p2c_index", Index(Columns(f.TransposeP2c, f.P2cSpan)), bh, S, S)], Attributes.From(("axis", -1)));
            if (f.TransposeP2c)
            {
                p2c = b.Permute(p2c, [0, 2, 1]);
            }

            relative = b.Add(relative, b.Binary("Div", p2c, c));
        }

        scores = b.Reshape(b.Add(scores, relative), f.Batch, H, S, S);
        Value Condition(string name)
        {
            if (!f.ConstantCondition)
            {
                // A key mask: about half of the keys removed, different for every row.
                return b.Binary("Less", tg.InF(name, f.Batch, 1, S, S), Scalar(b, 0f));
            }

            // Padding: the last two rows and columns removed, so those query rows see no key.
            var padded = new float[S * S];
            for (int i = 0; i < S; i++)
            {
                for (int j = 0; j < S; j++)
                {
                    padded[i * S + j] = i >= S - 2 || j >= S - 2 ? 1f : 0f;
                }
            }

            return ConstF(b, name, padded, 1, 1, S, S);
        }

        var condition = Condition("mask");
        if (f.Fill)
        {
            scores = b.Emit1("Where", [condition, Scalar(b, float.MinValue), scores]);
        }

        var p = b.Emit1("Softmax", [scores]);
        if (f.ZeroFill)
        {
            p = b.Emit1("Where", [f.OtherZeroCondition ? Condition("other_mask") : condition, Scalar(b, 0f), p]);
        }

        b.Output("y", b.Emit1("BatchMatMul", [b.Reshape(p, bh, S, S), v]));
        return b.Build();
    }

    [Theory]
    [InlineData(true, true, true, true, false)]
    [InlineData(true, true, true, true, true)]   // padding rows without any key: zeros, as the export's XSoftmax gives
    [InlineData(true, true, true, false, false)]
    [InlineData(true, true, false, false, false)]
    [InlineData(true, false, true, true, false)]
    [InlineData(false, true, true, true, false)]
    public void DisentangledTermsBecomeTheDisentangledBias(bool c2p, bool p2c, bool fill, bool zeroFill, bool constantCondition)
    {
        var attention = AssertFused(Deberta(new DebertaForm(c2p, p2c, fill, zeroFill, constantCondition)));

        // Query row − key row d reads column clamp(d + span, 0, 2 · span − 1), for d = −(S − 1) .. S − 1.
        long[] expected = [.. Enumerable.Range(-(S - 1), 2 * S - 1).Select(d => (long)Math.Clamp(d + Span, 0, 2 * Span - 1))];
        Assert.Equal(expected, DisentangledAttention.Index(attention));
        Assert.Equal(new Shape(S, H, 4 * Span), attention.Inputs[^1].Shape);
        Assert.Equal(fill ? 5 : 4, attention.Inputs.Length);
    }

    [Theory]
    [InlineData(2, false)]
    [InlineData(3, true)]
    public void DisentangledTermsOfALargerBatchBecomeTheDisentangledBias(int batch, bool constantCondition)
    {
        // The batched form takes the disentangled bias as [B·S, H, 2W] rows (#1569).
        var attention = AssertFused(Deberta(new DebertaForm(ConstantCondition: constantCondition, Batch: batch)));

        Assert.Equal(S, BatchedAttention.SequenceRows(attention));
        Assert.Equal(new Shape(batch * S, H, 4 * Span), attention.Inputs[^1].Shape);
    }

    public static TheoryData<string> NearMisses => ["p2c not transposed", "index not by distance", "c2p of other rows", "p2c of another span", "other zero condition"];

    [Theory]
    [MemberData(nameof(NearMisses))]
    public void DisentangledNearMissesDoNotFuse(string miss)
    {
        var g = Deberta(miss switch
        {
            "p2c not transposed" => new DebertaForm(TransposeP2c: false),
            "index not by distance" => new DebertaForm(DistanceIndex: false),
            "c2p of other rows" => new DebertaForm(C2pOfOtherRows: true),
            "p2c of another span" => new DebertaForm(P2cSpan: Span + 1),
            "other zero condition" => new DebertaForm(OtherZeroCondition: true),
            _ => throw new ArgumentException(miss),
        });

        Assert.Same(g, new AttentionFusion().Run(g));
    }
}
