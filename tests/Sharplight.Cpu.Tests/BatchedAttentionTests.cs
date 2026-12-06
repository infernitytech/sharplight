using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The batched form of Attention (equal-length sequences, <see cref="BatchedAttention"/>) and its additive masks: one bias per key
/// row or a per-query mask, on the tiled and the general kernel, against the naive reference per sequence.
/// </summary>
public class BatchedAttentionTests
{
    /// <summary>
    /// mask: 0 none, 1 one bias per key row, 2 a [rows, keys] mask per query (batch 1), 3 a [batch · rows, keys] mask per query of its own
    /// sequence's keys (#1569), 4 a per-head [heads, rows, keys] mask shared by every sequence (#1919). Value width 8 runs the tiled kernel,
    /// 12 the general one; 4 rows or fewer per pass take the row path.
    /// </summary>
    [Theory]
    [InlineData(1, 1, 1, 4, 0)]
    [InlineData(3, 7, 7, 4, 0)]
    [InlineData(2, 37, 37, 3, 0)]
    [InlineData(4, 20, 9, 2, 0)]
    [InlineData(3, 7, 7, 4, 1)]
    [InlineData(2, 37, 37, 3, 1)]
    [InlineData(5, 1, 6, 2, 1)]
    [InlineData(1, 40, 33, 2, 2)]
    [InlineData(1, 2, 5, 2, 2)]
    [InlineData(3, 7, 7, 4, 3)]
    [InlineData(2, 37, 37, 3, 3)]
    [InlineData(4, 20, 9, 2, 3)]
    [InlineData(2, 37, 37, 3, 3, 12)]
    [InlineData(3, 2, 5, 2, 3, 12)]
    [InlineData(3, 7, 7, 4, 4)]
    [InlineData(2, 37, 37, 3, 4)]
    [InlineData(4, 20, 9, 2, 4)]
    [InlineData(2, 37, 37, 3, 4, 12)]
    [InlineData(1, 2, 5, 3, 4)]
    [InlineData(2, 2, 5, 3, 4, 12)]
    [InlineData(16, 16, 16, 4, 4)]
    public void MatchesPerSequenceReference(int batch, int rows, int keys, int heads, int mask, int Dv = 8)
    {
        const int D = 16;
        float scale = 0.3f;
        int t = batch * rows;
        int s = batch * keys;
        var q = Kit.Rand(t * heads * D, 1);
        var k = Kit.Rand(s * heads * D, 2);
        var v = Kit.Rand(s * heads * Dv, 3);
        float[]? maskData = mask switch
        {
            1 => [.. Enumerable.Range(0, s).Select(j => j % 4 == 3 ? -10000f : 0.2f * (j % 3))],
            2 => [.. Enumerable.Range(0, rows * keys).Select(i => 0.1f * (i % 5) - (i % 7 == 0 ? 50f : 0f))],
            3 => [.. Enumerable.Range(0, t * keys).Select(i => 0.1f * (i % 5) - (i % 7 == 0 ? 50f : 0f))],
            4 => [.. Enumerable.Range(0, heads * rows * keys).Select(i => 0.1f * (i % 5) - (i % 7 == 0 ? 50f : 0f))],
            _ => null,
        };
        var tg = new TestGraph();
        var qi = tg.InF("q", TestGraph.T, heads, D);
        var ki = tg.InF("k", Dim.Of(s), heads, D);
        var vi = tg.InF("v", Dim.Of(s), heads, Dv);
        Value[] operands = [qi, ki, vi];
        Value? mi = null;
        if (maskData is not null)
        {
            mi = mask switch
            {
                1 => tg.InF("mask", Dim.Of(s)),
                2 => tg.InF("mask", Dim.Of(rows), Dim.Of(keys)),
                4 => tg.InF("mask", Dim.Of(heads), Dim.Of(rows), Dim.Of(keys)),
                _ => tg.InF("mask", TestGraph.T, Dim.Of(keys)),
            };
            operands = [.. operands, mi];
        }

        var attributes = Attributes.From(("scale", scale), (BatchedAttention.RowsAttribute, (long)rows), (BatchedAttention.KeysAttribute, (long)keys));
        tg.B.Output("o", tg.B.Emit1("Attention", operands, attributes));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: Math.Max(64, t));
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        if (mi is not null)
        {
            Kit.Set(m, mi, maskData!);
        }

        var p = Kit.P(t);
        m.Run(p);
        var got = Kit.Out(m, "o", p);
        var expected = new List<float>();
        for (int b = 0; b < batch && mask == 4; b++)
        {
            // Per head: the head's columns of the sequence against its mask, interleaved back into [rows, heads, Dv].
            var perHead = Enumerable.Range(0, heads).Select(h => Ref.Attention(Columns(q, b * rows, rows, heads, D, h), rows, 1, D,
                Columns(k, b * keys, keys, heads, D, h), Columns(v, b * keys, keys, heads, Dv, h), keys, 1, Dv, scale, 0, causal: false,
                mask: Slice(maskData!, h * rows, rows, keys))).ToArray();
            for (int r = 0; r < rows; r++)
            {
                for (int h = 0; h < heads; h++)
                {
                    expected.AddRange(perHead[h].AsSpan(r * Dv, Dv).ToArray());
                }
            }
        }

        for (int b = 0; b < batch && mask != 4; b++)
        {
            float[]? sequenceMask = mask switch
            {
                1 => [.. Enumerable.Range(0, rows * keys).Select(i => maskData![b * keys + i % keys])],
                2 => maskData,
                3 => Slice(maskData!, b * rows, rows, keys),
                _ => null,
            };
            expected.AddRange(Ref.Attention(Slice(q, b * rows, rows, heads * D), rows, heads, D, Slice(k, b * keys, keys, heads * D),
                Slice(v, b * keys, keys, heads * Dv), keys, heads, Dv, scale, 0, causal: false, mask: sequenceMask));
        }

        Kit.AssertClose([.. expected], got, 2e-5, 2e-4);
    }

    private static float[] Columns(float[] a, int row0, int count, int heads, int width, int h)
        => [.. Enumerable.Range(row0, count).SelectMany(r => a.AsSpan((r * heads + h) * width, width).ToArray())];

    private static float[] Slice(float[] a, int row0, int count, int rowLength) => a.AsSpan(row0 * rowLength, count * rowLength).ToArray();
}
