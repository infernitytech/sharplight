using Sharplight.Graph;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The Attention op's learned position bias (<c>position_bias</c> / <c>position_bias_range</c>, T5) on the tiled kernel's row and lane paths
/// (#1550), against a direct evaluation of the definition.
/// </summary>
public class PositionBiasAttentionTests
{
    /// <summary>
    /// Softmax over the keys of scale · q·k + bias[h, clamp(key − query position, −R, R)] (+ mask) per query row and head; the query at row t
    /// sits at key position t + S − T.
    /// </summary>
    private static float[] Reference(float[] q, float[] k, float[] v, int t, int s, int hq, int hkv, int d, float scale, float[] bias, int range,
        float[]? mask, bool causal)
    {
        var y = new float[t * hq * d];
        var scores = new double[s];
        for (int i = 0; i < t; i++)
        {
            int position = i + s - t;
            for (int h = 0; h < hq; h++)
            {
                int hk = h / (hq / hkv);
                double max = double.NegativeInfinity;
                for (int j = 0; j < s; j++)
                {
                    if (causal && j > position)
                    {
                        scores[j] = double.NegativeInfinity;
                        continue;
                    }

                    double dot = 0;
                    for (int c = 0; c < d; c++)
                    {
                        dot += (double)q[(i * hq + h) * d + c] * k[(j * hkv + hk) * d + c];
                    }

                    scores[j] = dot * scale + bias[h * (2 * range + 1) + Math.Clamp(j - position, -range, range) + range] + (mask?[i * s + j] ?? 0);
                    max = Math.Max(max, scores[j]);
                }

                double sum = 0;
                for (int j = 0; j < s; j++)
                {
                    scores[j] = Math.Exp(scores[j] - max);
                    sum += scores[j];
                }

                for (int c = 0; c < d; c++)
                {
                    double acc = 0;
                    for (int j = 0; j < s; j++)
                    {
                        acc += scores[j] * v[(j * hkv + hk) * d + c];
                    }

                    y[(i * hq + h) * d + c] = (float)(acc / sum);
                }
            }
        }

        return y;
    }

    [Theory]
    [InlineData(2, 2, 4, 4, false, false)]       // decode-sized: the row path
    [InlineData(37, 37, 4, 2, false, true)]      // lane path, grouped heads, a mask
    [InlineData(200, 200, 8, 8, false, false)]   // several key blocks
    [InlineData(200, 200, 4, 1, true, false)]    // causal, one KV head
    [InlineData(24, 90, 2, 2, false, true)]      // cross-attention: queries at the last key positions
    public void PositionBiasMatchesTheDefinition(int t, int s, int hq, int hkv, bool causal, bool useMask)
    {
        const int D = 32;
        const int Range = 9;
        const float Scale = 0.125f;
        var q = Kit.Rand(t * hq * D, 1);
        var k = Kit.Rand(s * hkv * D, 2);
        var v = Kit.Rand(s * hkv * D, 3);
        var bias = Kit.Rand(hq * (2 * Range + 1), 4, 2f);
        var mask = useMask ? Kit.Rand(t * s, 5) : null;

        var tg = new TestGraph();
        var qi = tg.InF("q", t, hq, D);
        var ki = tg.InF("k", s, hkv, D);
        var vi = tg.InF("v", s, hkv, D);
        var mi = useMask ? tg.InF("mask", t, s) : null;
        var attributes = Attributes.From(("scale", Scale), ("causal", causal), ("position_bias", bias), ("position_bias_range", Range));
        tg.B.Output("o", tg.B.Emit1("Attention", mi is null ? [qi, ki, vi] : [qi, ki, vi, mi], attributes));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: Math.Max(t, s));
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        if (mi is not null)
        {
            Kit.Set(m, mi, mask!);
        }

        var p = Kit.P(t);
        m.Run(p);

        Kit.AssertClose(Reference(q, k, v, t, s, hq, hkv, D, Scale, bias, Range, mask, causal), Kit.Out(m, "o", p), 2e-5, 2e-4);
    }
}
