using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Bidirectional self-attention over more than 65,535 query rows (#2467): CUDA (and many Vulkan devices) allow at most 65,535 workgroups
/// along grid y and z, and the per-(head, row) kernels (<c>main</c>, the key ranges' <c>combine</c>) put the rows on y. Wan FLF2V's
/// default 1280x720x81 video has 75,600 rows, HunyuanVideo's 119,056; before the row fold their launches failed with "invalid argument".
/// Head size 12 runs <c>main</c> (no flash kernel takes it), 16 the flash kernel with key ranges and their <c>combine</c> (as
/// HunyuanVideo's tiny model, whose blocks allow f16 score products); some rows on both sides of the fold (65,535) are checked against a double-precision reference.
/// #2472: the latent-attention kernel <c>fa_mqa</c> (rows on y, key ranges on z) folds its row planes onto x, and the batched flash forms
/// (<c>fa</c> / <c>fe</c> / <c>fes</c>, grid z = sequences x key ranges) fold their z planes onto y.
/// </summary>
public sealed class LongRowsAttentionTests
{
    [Theory]
    [InlineData(70_000, 2, 12, false, false)]
    [InlineData(70_000, 2, 16, false, false)]
    [InlineData(70_000, 2, 12, true, false)]
    [InlineData(70_000, 2, 16, true, true)]
    [InlineData(119_056, 2, 16, true, true)]   // HunyuanVideo 1280x720x129: a key-padding bias (its text rows), f16 products, key ranges and their combine
    public void RowsPastTheGridLimitAreComputed(int rows, int heads, int d, bool keyBias, bool f16Products)
    {
        Gpu.Require();
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, d);
        var k = tg.InF("k", keyBias ? Dim.Of(rows) : TG.T, heads, d);
        var v = tg.InF("v", keyBias ? Dim.Of(rows) : TG.T, heads, d);
        float scale = 1f / MathF.Sqrt(d);
        // The last 100 keys are padding (HunyuanVideo's text rows past the prompt), every 7th key gets a small bias.
        float[] bias = [.. Enumerable.Range(0, rows).Select(j => j >= rows - 100 ? -10000f : j % 7 == 3 ? 0.5f : 0f)];
        Value[] operands = keyBias ? [q, k, v, tg.Const("mask", bias, rows)] : [q, k, v];
        tg.B.Output("o", tg.B.Emit1("Attention", operands, Attributes.From(("scale", scale), (StandardOps.F16ProductsAttribute, f16Products))));
        int n = rows * heads * d;
        var qData = Rnd.F(n, 31, 3f);   // peaked scores: outputs well away from the values' mean
        var kData = Rnd.F(n, 32, 1f);
        var vData = Rnd.F(n, 33, 1f);
        var step = new Step(rows, 0, (q, qData), (k, kData), (v, vData));
        var o = Diff.RunVulkan(tg.B.Build(), [step], maxTokens: rows, ctx: rows)[0];
        Assert.Equal(n, o.Length);

        int[] checkedRows = [0, 1, 4_097, 65_534, 65_535, 65_536, 65_537, 69_000, rows - 2, rows - 1];
        var scores = new double[rows];
        foreach (int t in checkedRows)
        {
            for (int h = 0; h < heads; h++)
            {
                double max = double.NegativeInfinity;
                for (int j = 0; j < rows; j++)
                {
                    double s = 0;
                    for (int i = 0; i < d; i++)
                    {
                        s += (double)qData[(t * heads + h) * d + i] * kData[(j * heads + h) * d + i];
                    }

                    scores[j] = s * scale + (keyBias ? bias[j] : 0);
                    max = Math.Max(max, scores[j]);
                }

                double den = 0;
                var num = new double[d];
                for (int j = 0; j < rows; j++)
                {
                    double p = Math.Exp(scores[j] - max);
                    den += p;
                    for (int i = 0; i < d; i++)
                    {
                        num[i] += p * vData[(j * heads + h) * d + i];
                    }
                }

                for (int i = 0; i < d; i++)
                {
                    double expected = num[i] / den;
                    float actual = o[(t * heads + h) * d + i];
                    Assert.True(Math.Abs(actual - expected) <= (f16Products ? 5e-3 + 1e-2 * Math.Abs(expected) : 1e-4 + 1e-3 * Math.Abs(expected)),
                        $"row {t} head {h} dim {i}: {actual} vs {expected} (rows={rows} D={d})");
                }
            }
        }
    }

    /// <summary>
    /// A causal prompt pass of more than 65,535 rows over one K = V cache row for 16 query heads (absorbed multi-head latent attention's
    /// shape): <c>fa_mqa</c> with one key range per row, before #2472 a grid of that many rows on y ("invalid argument" on CUDA).
    /// </summary>
    [Fact]
    public void LatentAttentionRowsPastTheGridLimitAreComputed()
    {
        Gpu.Require();
        const int rows = 70_000, heads = 16, d = 64;
        var tg = new TG();
        var qi = tg.InF("q", TG.T, heads, d);
        var ki = tg.InF("k", TG.T, 1, d);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), 1, d);
        tg.B.CacheWrite(kc, ki);
        tg.B.RuntimeScalar("n_past");
        float scale = 1f / MathF.Sqrt(d);
        var attrs = Attributes.From(("scale", scale), ("offset", "n_past"), ("v_dims", (long)d));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, kc], attrs));
        var qData = Rnd.F(rows * heads * d, 41, 2f);
        var kData = Rnd.F(rows * d, 42, 1f);
        var o = Diff.RunVulkan(tg.B.Build(), [new Step(rows, 0, (qi, qData), (ki, kData))], maxTokens: rows, ctx: rows)[0];
        Assert.Equal(rows * heads * d, o.Length);

        // The cache holds f16 rows; keys and values are the same rows.
        var kv = kData.Select(x => (double)(float)(Half)x).ToArray();
        var scores = new double[rows];
        foreach (int t in (int[])[0, 1, 4_097, 65_534, 65_535, 65_536, 65_537, 69_000, rows - 1])
        {
            foreach (int h in (int[])[0, 7, heads - 1])
            {
                double max = double.NegativeInfinity;
                for (int j = 0; j <= t; j++)
                {
                    double s = 0;
                    for (int i = 0; i < d; i++)
                    {
                        s += (double)qData[(t * heads + h) * d + i] * kv[j * d + i];
                    }

                    scores[j] = s * scale;
                    max = Math.Max(max, scores[j]);
                }

                double den = 0;
                var num = new double[d];
                for (int j = 0; j <= t; j++)
                {
                    double p = Math.Exp(scores[j] - max);
                    den += p;
                    for (int i = 0; i < d; i++)
                    {
                        num[i] += p * kv[j * d + i];
                    }
                }

                for (int i = 0; i < d; i++)
                {
                    double expected = num[i] / den;
                    float actual = o[(t * heads + h) * d + i];
                    Assert.True(Math.Abs(actual - expected) <= 5e-3 + 1e-2 * Math.Abs(expected), $"row {t} head {h} dim {i}: {actual} vs {expected}");
                }
            }
        }
    }

    /// <summary>
    /// The batched form (<see cref="BatchedAttention"/>) over more than 65,535 short sequences (many tiny windows of a huge image):
    /// its flash kernels put sequences x key ranges on grid z, folded onto y since #2472. Head size 16 and 64 take different flash kernels.
    /// </summary>
    [Theory]
    [InlineData(70_000, 4, 4, 16)]
    [InlineData(70_000, 8, 8, 64)]
    [InlineData(140_000, 4, 6, 32)]
    public void BatchedSequencesPastTheGridLimitAreComputed(int batch, int seqRows, int seqKeys, int d)
    {
        Gpu.Require();
        const int heads = 2;
        int rows = batch * seqRows, keys = batch * seqKeys;
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, d);
        var k = tg.InF("k", Dim.Of(keys), heads, d);
        var v = tg.InF("v", Dim.Of(keys), heads, d);
        float scale = 1f / MathF.Sqrt(d);
        var attrs = Attributes.From(("scale", scale), (BatchedAttention.RowsAttribute, (long)seqRows), (BatchedAttention.KeysAttribute, (long)seqKeys));
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], attrs));
        var qData = Rnd.F(rows * heads * d, 51, 3f);
        var kData = Rnd.F(keys * heads * d, 52, 1f);
        var vData = Rnd.F(keys * heads * d, 53, 1f);
        var o = Diff.RunVulkan(tg.B.Build(), [new Step(rows, 0, (q, qData), (k, kData), (v, vData))], maxTokens: rows, ctx: rows)[0];
        Assert.Equal(rows * heads * d, o.Length);

        var scores = new double[seqKeys];
        foreach (int b in (int[])[0, 1, 16_383, 32_767, 65_534, 65_535, 65_536, 65_537, batch - 1])
        {
            for (int r = 0; r < seqRows; r++)
            {
                int t = b * seqRows + r;
                for (int h = 0; h < heads; h++)
                {
                    double max = double.NegativeInfinity;
                    for (int j = 0; j < seqKeys; j++)
                    {
                        int key = b * seqKeys + j;
                        double s = 0;
                        for (int i = 0; i < d; i++)
                        {
                            s += (double)qData[(t * heads + h) * d + i] * kData[(key * heads + h) * d + i];
                        }

                        scores[j] = s * scale;
                        max = Math.Max(max, scores[j]);
                    }

                    double den = 0;
                    var num = new double[d];
                    for (int j = 0; j < seqKeys; j++)
                    {
                        double p = Math.Exp(scores[j] - max);
                        den += p;
                        for (int i = 0; i < d; i++)
                        {
                            num[i] += p * vData[((b * seqKeys + j) * heads + h) * d + i];
                        }
                    }

                    for (int i = 0; i < d; i++)
                    {
                        double expected = num[i] / den;
                        float actual = o[(t * heads + h) * d + i];
                        Assert.True(Math.Abs(actual - expected) <= 5e-3 + 1e-2 * Math.Abs(expected), $"sequence {b} row {r} head {h} dim {i}: {actual} vs {expected}");
                    }
                }
            }
        }
    }
}
