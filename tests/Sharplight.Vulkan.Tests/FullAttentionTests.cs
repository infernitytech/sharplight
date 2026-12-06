using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Bidirectional Attention over f32 K/V (encoders): the batched form, additive masks, and the strict-precision accuracy of the
/// split-f16 flash kernel, against the CPU oracle.
/// </summary>
public sealed class FullAttentionTests
{
    /// <summary>
    /// Under strict precision f32 attention keeps near-f32 accuracy: the flash kernel splits Q, K, V and P into two f16 parts.
    /// Reduced precision runs single f16 products and is allowed f16-level error.
    /// </summary>
    [Theory]
    [InlineData(1, 197, 12, 64, false)]
    [InlineData(1, 1500, 6, 64, false)]
    [InlineData(3, 50, 4, 64, false)]
    [InlineData(2, 77, 4, 32, false)]
    [InlineData(2, 77, 4, 80, false)]
    [InlineData(1, 197, 12, 64, true)]
    [InlineData(3, 50, 4, 64, true)]
    public void BatchedStrictAccuracy(int batch, int rows, int heads, int d, bool reduced)
    {
        var (g, step) = Graph(batch, rows, rows, heads, d, mask: 0, seed: 1, magnitude: 2f);
        double tol = reduced ? 2e-2 : 5e-6;
        Diff.Check("Attention.full", g, step, atol: tol, rtol: tol, maxTokens: batch * rows, allowReducedPrecision: reduced,
            what: $"b={batch} rows={rows} H={heads} D={d} reduced={reduced}");
    }

    /// <summary>
    /// Queries, keys and values far outside f16's range (about 6.5e4) or far below it keep near-f32 accuracy in the split-f16 flash
    /// kernels (fe, and fa for the windowed form): each query row, key row and V tile is brought into f16's range by a power of two
    /// before the split (XTTS's Perceiver resampler attends over latents of 1e10).
    /// </summary>
    [Theory]
    [InlineData(1e6f, 1e-6f, 1e6f, false)]
    [InlineData(1e9f, 1e-8f, 1e10f, false)]
    [InlineData(3e-6f, 2e5f, 1e-7f, false)]
    [InlineData(1e6f, 1e-6f, 1e6f, true)]
    [InlineData(2f, 2f, 1f, true)]
    public void SplitHalfLargeMagnitudes(float qMagnitude, float kMagnitude, float vMagnitude, bool windowed)
    {
        int batch = windowed ? 1 : 2;
        var (g, step) = Graph(batch, 97, 97, 4, 64, mask: 0, seed: 5, magnitude: qMagnitude, kMagnitude: kMagnitude, vMagnitude: vMagnitude,
            window: windowed ? 40 : 0);
        Diff.Check("Attention.full.magnitudes", g, step, atol: 5e-6 * vMagnitude, rtol: 5e-6, maxTokens: batch * 97,
            what: $"q={qMagnitude} k={kMagnitude} v={vMagnitude} windowed={windowed}");
    }

    /// <summary>Fast matrix precision runs f32 attention on the single-product f16 flash kernel, with f16-level error.</summary>
    [Theory]
    [InlineData(1, 197, 12, 64)]
    [InlineData(1, 1500, 6, 64)]
    [InlineData(3, 50, 4, 64)]
    [InlineData(8, 197, 12, 64)]
    [InlineData(8, 257, 16, 64)]
    public void FastPrecision(int batch, int rows, int heads, int d)
    {
        var (g, step) = Graph(batch, rows, rows, heads, d, mask: 0, seed: 1, magnitude: 2f);
        Diff.Check("Attention.full.fast", g, step, atol: 2e-2, rtol: 2e-2, maxTokens: batch * rows, precision: MatrixPrecision.Fast,
            what: $"b={batch} rows={rows} H={heads} D={d}");
    }

    /// <summary>
    /// One dominant key and many keys far below it (#1813): every key but the first scores 15 below it, so their probabilities (e^-15, about
    /// 3.06e-7) lie in f16's subnormal range, and the output is their share alone (the first key's V is zero, the others' 10^4: about 0.600).
    /// Flash attention stores P as f16 for the P·V product, and f16 subnormals are multiples of 2^-24 (e^-15 rounds to 5 · 2^-24, 2.6 % low),
    /// so fa scales P by a power of two (FA_PH) before the conversion. Without it the output was 2.6 % low wherever the key range holds the
    /// first key.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void FastPrecisionKeepsProbabilitiesFarBelowTheMaximum(int batch)
    {
        const int Rows = 197;
        const int Heads = 4;
        const int D = 64;
        var tg = new TG();
        var q = tg.InF("q", TG.T, Heads, D);
        var k = tg.InF("k", Dim.Of((long)batch * Rows), Heads, D);
        var v = tg.InF("v", Dim.Of((long)batch * Rows), Heads, D);
        var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(D)) };
        if (batch > 1)
        {
            attributes.Add((BatchedAttention.RowsAttribute, (long)Rows));
            attributes.Add((BatchedAttention.KeysAttribute, (long)Rows));
        }

        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From([.. attributes])));
        int n = batch * Rows * Heads * D;
        var qData = new float[n];
        var kData = new float[n];
        var vData = new float[n];
        for (int row = 0; row < batch * Rows; row++)
        {
            bool first = row % Rows == 0;
            for (int h = 0; h < Heads; h++)
            {
                int at = (row * Heads + h) * D;
                qData[at] = 8f;                 // scores q · k / 8: 15 for each sequence's first key, 0 for the others
                kData[at] = first ? 15f : 0f;
                for (int i = 0; i < D; i++)
                {
                    vData[at + i] = first ? 0f : 1e4f;
                }
            }
        }

        var step = new Step(batch * Rows, 0, (q, qData), (k, kData), (v, vData));
        Diff.Check("Attention.full.subnormal-p", tg.B.Build(), step, atol: 1e-4, rtol: 4e-3, maxTokens: batch * Rows, precision: MatrixPrecision.Fast,
            what: $"b={batch}");
    }

    /// <summary>Key-padding biases (one per key row) and per-query masks, on the scalar and flash kernels.</summary>
    [Theory]
    [InlineData(1, 3, 1)]
    [InlineData(4, 3, 1)]
    [InlineData(1, 40, 1)]
    [InlineData(4, 40, 1)]
    [InlineData(1, 3, 2)]
    [InlineData(1, 100, 2)]
    public void Masks(int batch, int rows, int mask)
    {
        var (g, step) = Graph(batch, rows, rows, 4, 64, mask, seed: 7, magnitude: 1f);
        Diff.Check("Attention.mask", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: batch * rows, what: $"b={batch} rows={rows} mask={mask}");
    }

    /// <summary>
    /// A key-padding bias together with T5's relative position bias (the Chronos encoder's mask of missing values, #93), on the scalar and flash
    /// kernels and without matrix units.
    /// </summary>
    [Theory]
    [InlineData(3, false)]
    [InlineData(40, false)]
    [InlineData(300, false)]
    [InlineData(40, true)]
    public void MaskWithPositionBias(int rows, bool withoutMatrixUnits)
    {
        var (g, step) = Graph(1, rows, rows, 4, 64, mask: 1, seed: 13, magnitude: 1f, positionBiasRange: 16);
        Diff.Check("Attention.mask-position-bias", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: rows,
            disabledFeatures: withoutMatrixUnits ? new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixWorkgroup } : null,
            what: $"rows={rows} withoutMatrixUnits={withoutMatrixUnits}");
    }

    /// <summary>
    /// The batched form with T5's position bias, distances within each sequence (#1569), beside no mask, a key mask (1) or a per-sequence
    /// [B·R, L] mask (3, an exported [B, 1, S, S] mask): few rows on the per-(head, query) kernel, more on <c>fa</c>.
    /// </summary>
    [Theory]
    [InlineData(4, 5, 5, 0)]
    [InlineData(2, 40, 40, 1)]
    [InlineData(3, 70, 70, 3)]
    [InlineData(2, 300, 300, 3)]
    [InlineData(3, 20, 33, 0)]
    public void BatchedPositionBias(int batch, int rows, int keys, int mask)
    {
        var (g, step) = Graph(batch, rows, keys, 4, 64, mask, seed: 17, magnitude: 1f, positionBiasRange: 16);
        Diff.Check("Attention.batched-position-bias", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: batch * Math.Max(rows, keys),
            what: $"b={batch} {rows}x{keys} mask={mask}");
    }

    /// <summary>The batched form's per-sequence mask [B·R, L] (#1569) on the encoder flash kernels.</summary>
    [Theory]
    [InlineData(3, 70, 70)]
    [InlineData(2, 300, 300)]
    [InlineData(4, 50, 33)]
    public void BatchedSequenceMask(int batch, int rows, int keys)
    {
        var (g, step) = Graph(batch, rows, keys, 4, 64, mask: 3, seed: 19, magnitude: 1f);
        Diff.Check("Attention.batched-sequence-mask", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: batch * Math.Max(rows, keys),
            what: $"b={batch} {rows}x{keys}");
    }

    /// <summary>
    /// The batched form's per-head mask [H, R, L] shared by every sequence (ESMFold's triangle attentions, #1919): few rows on the
    /// per-(head, query) kernel, more on the flash kernels, head size 32 as ESMFold's.
    /// </summary>
    [Theory]
    [InlineData(4, 5, 5, 4, 64)]
    [InlineData(3, 70, 70, 4, 64)]
    [InlineData(2, 300, 300, 4, 64)]
    [InlineData(4, 50, 33, 4, 64)]
    [InlineData(40, 40, 40, 4, 32)]
    [InlineData(1, 130, 130, 8, 32)]
    public void BatchedHeadMask(int batch, int rows, int keys, int heads, int d)
    {
        var (g, step) = Graph(batch, rows, keys, heads, d, mask: 4, seed: 23, magnitude: 1f);
        Diff.Check("Attention.batched-head-mask", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: batch * Math.Max(rows, keys),
            what: $"b={batch} {rows}x{keys} H={heads} D={d}");
    }

    /// <summary>The per-head mask (#1919) without matrix units (the f32 encoder flash kernel).</summary>
    [Theory]
    [InlineData(3, 70, 70, 4, 64)]
    [InlineData(40, 40, 40, 4, 32)]
    public void BatchedHeadMaskWithoutMatrixUnits(int batch, int rows, int keys, int heads, int d)
    {
        var (g, step) = Graph(batch, rows, keys, heads, d, mask: 4, seed: 29, magnitude: 1f);
        Diff.Check("Attention.simt-head-mask", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: batch * Math.Max(rows, keys),
            disabledFeatures: new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixWorkgroup },
            what: $"b={batch} {rows}x{keys} H={heads} D={d}");
    }

    /// <summary>Queries and keys of different lengths per sequence (cross-attention within each batch entry).</summary>
    [Theory]
    [InlineData(2, 5, 9)]
    [InlineData(3, 70, 33)]
    public void BatchedCross(int batch, int rows, int keys)
    {
        var (g, step) = Graph(batch, rows, keys, 4, 64, mask: 0, seed: 3, magnitude: 1f);
        Diff.Check("Attention.batched-cross", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: batch * Math.Max(rows, keys), what: $"b={batch} {rows}x{keys}");
    }

    /// <summary>
    /// Without matrix units the f32 encoder flash kernel (fes) serves these forms: plain, batched, cross, both mask kinds and
    /// key ranges (1500 rows); head sizes above 64 take two (up to 128) or four (up to 256) lanes per query.
    /// </summary>
    [Theory]
    [InlineData(1, 197, 197, 12, 64, 0)]
    [InlineData(3, 50, 50, 4, 64, 1)]
    [InlineData(1, 100, 100, 4, 64, 2)]
    [InlineData(2, 77, 77, 4, 32, 0)]
    [InlineData(3, 70, 33, 4, 64, 0)]
    [InlineData(1, 1500, 1500, 6, 64, 0)]
    [InlineData(2, 77, 77, 4, 80, 0)]
    [InlineData(1, 197, 197, 4, 128, 0)]
    [InlineData(3, 50, 50, 4, 96, 1)]
    [InlineData(1, 100, 100, 4, 128, 2)]
    [InlineData(3, 70, 33, 4, 128, 0)]
    [InlineData(1, 1500, 1500, 2, 128, 0)]
    [InlineData(2, 77, 77, 2, 256, 0)]
    [InlineData(1, 300, 300, 2, 160, 1)]
    public void WithoutMatrixUnits(int batch, int rows, int keys, int heads, int d, int mask)
    {
        var (g, step) = Graph(batch, rows, keys, heads, d, mask, seed: 11, magnitude: 2f);
        Diff.Check("Attention.simt", g, step, atol: 5e-6, rtol: 5e-6, maxTokens: batch * Math.Max(rows, keys),
            disabledFeatures: new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixWorkgroup },
            what: $"b={batch} {rows}x{keys} H={heads} D={d} mask={mask}");
    }

    /// <summary>
    /// Cross attention of a few query rows over many source rows (a speech decoder's step against Whisper's 1500 encoder rows) splits the
    /// keys over several workgroups and combines them (#939); more rows take the flash kernels. Every row count in one compiled graph.
    /// </summary>
    [Theory]
    [InlineData(1500, 20, 64, false)]
    [InlineData(37, 4, 64, false)]
    [InlineData(1500, 8, 64, true)]
    public void CrossAttentionOfFewRows(int keys, int heads, int d, bool reduced)
    {
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, d);
        var k = tg.InF("k", Dim.Of(keys), heads, d);
        var v = tg.InF("v", Dim.Of(keys), heads, d);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(d)), ("causal", false))));
        var kv = new[] { (k, (Array)Rnd.F((long)keys * heads * d, 7, 2f)), (v, (Array)Rnd.F((long)keys * heads * d, 8, 1f)) };
        var steps = new[] { 1, 3, 4, 5, 9 }.Select((t, i) => new Step(t, 0, [(q, Rnd.F((long)t * heads * d, 20 + i, 2f)), .. kv])).ToList();
        double tol = reduced ? 2e-2 : 5e-6;
        Diff.Check("Attention.cross", tg.B.Build(), steps, atol: tol, rtol: tol, maxTokens: 16, allowReducedPrecision: reduced,
            what: $"keys={keys} H={heads} D={d} reduced={reduced}");
    }

    /// <summary>
    /// Cross attention over f16 K / V (an encoder-decoder's cached cross-attention states, #1419) reads the f16 rows in place, without an f32
    /// copy: the split-key decode form for few rows and the flash kernels for more, every row count in one compiled graph.
    /// </summary>
    [Theory]
    [InlineData(368, 8, 128, false)]
    [InlineData(1500, 20, 64, false)]
    [InlineData(37, 4, 64, true)]
    public void CrossAttentionOverF16Rows(int keys, int heads, int d, bool reduced)
    {
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, d);
        var k = tg.RandW("k", DataType.F16, 2f, keys, heads, d);
        var v = tg.RandW("v", DataType.F16, 1f, keys, heads, d);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(d)), ("causal", false))));
        var steps = new[] { 1, 3, 4, 5, 9, 40 }.Select((t, i) => new Step(t, 0, (q, Rnd.F((long)t * heads * d, 30 + i, 2f)))).ToList();
        double tol = reduced ? 2e-2 : 5e-3;
        ICompiledSegment? segment = null;
        Diff.Check("Attention.cross.f16", tg.B.Build(), steps, atol: tol, rtol: tol, allowReducedPrecision: reduced,
            what: $"keys={keys} H={heads} D={d} reduced={reduced}", inspect: m => segment = m.Segments[0]);
        if (segment is not null && ConvChannelsLastTests.LaunchLabels(segment) is { } labels)
        {
            var copies = labels.Where(l => l.Contains("dense_f32:attn-", StringComparison.Ordinal)).ToList();
            Assert.True(copies.Count == 0, $"f32 copies of the f16 K / V: {string.Join("; ", copies)}");
        }
    }

    /// <summary>
    /// An Attention graph over <paramref name="batch"/> sequences of <paramref name="rows"/> queries and <paramref name="keys"/> keys;
    /// mask 1 = one bias per key row (every third key masked), 2 = a per-query [rows, keys] mask (batch 1), 3 = a per-query mask of its own
    /// sequence's keys [batch · rows, keys], 4 = a per-head mask [heads, rows, keys] shared by every sequence; <paramref name="positionBiasRange"/> &gt; 0 adds a relative position bias over the distances ±range
    /// (within each sequence in the batched form).
    /// </summary>
    private static (ComputeGraph Graph, Step Step) Graph(int batch, int rows, int keys, int heads, int d, int mask, int seed, float magnitude,
        float? kMagnitude = null, float vMagnitude = 1f, long window = 0, int positionBiasRange = 0)
    {
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, d);
        // A window or a position bias of one sequence needs self-attention: keys share the queries' row symbol.
        var keyRows = window > 0 || (positionBiasRange > 0 && keys == rows) ? TG.T : Dim.Of((long)batch * keys);
        var k = tg.InF("k", keyRows, heads, d);
        var v = tg.InF("v", keyRows, heads, d);
        var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(d)) };
        if (window > 0)
        {
            attributes.Add(("window", window));
        }

        if (positionBiasRange > 0)
        {
            attributes.Add(("position_bias", Rnd.F(heads * (2 * positionBiasRange + 1), seed + 3, 1f)));
            attributes.Add(("position_bias_range", positionBiasRange));
        }

        if (batch > 1 || keys != rows || mask == 4)
        {
            attributes.Add((BatchedAttention.RowsAttribute, (long)rows));
            attributes.Add((BatchedAttention.KeysAttribute, (long)keys));
        }

        Value[] operands = [q, k, v];
        float[]? maskData = null;
        if (mask == 1)
        {
            maskData = [.. Enumerable.Range(0, batch * keys).Select(j => j % 3 == 2 ? -10000f : 0.25f * (j % 5))];
            operands = [.. operands, tg.Const("mask", maskData, batch * keys)];
        }
        else if (mask == 2)
        {
            maskData = [.. Enumerable.Range(0, rows * keys).Select(i => (i % keys) > (i / keys) + 1 ? float.NegativeInfinity : 0.1f * (i % 7))];
            operands = [.. operands, tg.Const("mask", maskData, rows, keys)];
        }
        else if (mask == 3)
        {
            maskData = [.. Enumerable.Range(0, batch * rows * keys).Select(i => (i * 7 + i / keys) % 5 == 4 ? -10000f : 0.1f * (i % 7))];
            operands = [.. operands, tg.Const("mask", maskData, batch * rows, keys)];
        }
        else if (mask == 4)
        {
            maskData = [.. Enumerable.Range(0, heads * rows * keys).Select(i => (i * 7 + i / keys) % 5 == 4 ? -10000f : 0.1f * (i % 7))];
            operands = [.. operands, tg.Const("mask", maskData, heads, rows, keys)];
        }

        tg.B.Output("o", tg.B.Emit1("Attention", operands, Attributes.From([.. attributes])));
        int t = batch * rows;
        int s = batch * keys;
        var step = new Step(t, 0, (q, Rnd.F(t * heads * d, seed, magnitude)), (k, Rnd.F(s * heads * d, seed + 1, kMagnitude ?? magnitude)),
            (v, Rnd.F(s * heads * d, seed + 2, vMagnitude)));
        return (tg.B.Build(), step);
    }
}
