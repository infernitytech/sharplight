using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Bidirectional self-attention over more than 65,535 query rows (#2467): CUDA (and many Vulkan devices) allow at most 65,535 workgroups
/// along grid y and z, and the per-(head, row) kernels (<c>main</c>, the key ranges' <c>combine</c>) put the rows on y. Wan FLF2V's
/// default 1280x720x81 video has 75,600 rows, HunyuanVideo's 119,056; before the row fold their launches failed with "invalid argument".
/// Head size 12 runs <c>main</c> (no flash kernel takes it), 16 the flash kernel with key ranges and their <c>combine</c> (as
/// HunyuanVideo's tiny model, whose blocks allow f16 score products); some rows on both sides of the fold (65,535) are checked against a double-precision reference.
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
}
