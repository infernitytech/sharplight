using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// DeBERTa's disentangled attention (He et al. 2021) for the <c>encoder</c> adapter: a query row i and a key row j of a sequence gain
/// c2p = q_i · K_r and p2c = k_j · Q_r, where K_r / Q_r are the shared relative position embeddings (after their LayerNorm) projected by the
/// layer's key / query projection and r is the column of the distance i − j: δ(i − j) + span clamped to [0, 2 span), δ being the
/// distance itself or, with position buckets, DeBERTa-v2's log buckets. The projected tables do not depend on the tokens, so they are
/// computed once on the host (derived f32 weights <c>layers.{i}.attention.relative_keys</c> / <c>relative_queries</c>, [heads, 2 span,
/// head size]); every pass multiplies them with its q / k rows (<c>MatMulId</c>, the head as the expert) and the attention op adds the two
/// terms by distance
/// (<see cref="DisentangledAttention"/>).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>encoder.attention.relative.*</c>): <c>span</c> (relative embedding rows / 2), <c>buckets</c> (position buckets, 0 =
/// exact distances), <c>max_distance</c> (the log buckets' maximum relative position), <c>terms</c> ("c2p,p2c", "c2p" or "p2c").
/// Weights: <c>relative_embedding.weight</c> [2 span, H], optional <c>relative_embedding_norm.{weight,bias}</c>; per layer optional
/// <c>attention.pos_k.{weight,bias}</c> / <c>attention.pos_q.{weight,bias}</c> (DeBERTa without <c>share_att_key</c>), else the layer's
/// <c>attention.k</c> / <c>attention.q</c>.
/// </remarks>
internal sealed class DisentangledPositions
{
    private const string Prefix = "attention.relative.";

    private readonly ModelSource _src;
    private readonly int _heads;
    private readonly int _headDim;
    private readonly int _hidden;
    private readonly float _eps;
    private readonly Lazy<float[]> _embeddings;

    private DisentangledPositions(ModelSource src, int heads, int hidden, float eps, int span, bool c2p, bool p2c, long[] columns)
    {
        _src = src;
        _heads = heads;
        _hidden = hidden;
        _headDim = hidden / heads;
        _eps = eps;
        Span = span;
        ContentToPosition = c2p;
        PositionToContent = p2c;
        Columns = columns;
        _embeddings = new Lazy<float[]>(NormedEmbeddings);
    }

    /// <summary>Relative embedding rows / 2: the c2p and p2c rows of the attention op are 2 · span wide.</summary>
    public int Span { get; }

    /// <summary>Whether the content-to-position term is present.</summary>
    public bool ContentToPosition { get; }

    /// <summary>Whether the position-to-content term is present.</summary>
    public bool PositionToContent { get; }

    /// <summary>The attention op's column table (<see cref="DisentangledAttention.IndexAttribute"/>).</summary>
    public long[] Columns { get; }

    /// <summary>The terms' share of the score scale: DeBERTa divides every term by √(head size · (1 + terms)).</summary>
    public int ScaleFactor => 1 + (ContentToPosition ? 1 : 0) + (PositionToContent ? 1 : 0);

    /// <summary>The disentangled attention of an encoder, or null when it has no relative embeddings.</summary>
    /// <param name="src">The encoder source.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="eps">LayerNorm epsilon of the relative embedding norm.</param>
    /// <param name="contextLength">Longest sequence: the column table covers the distances up to it.</param>
    /// <exception cref="InvalidDataException">The relative embedding table does not have 2 · span rows of the hidden size, or no term is named.</exception>
    public static DisentangledPositions? Read(ModelSource src, int heads, int hidden, float eps, int contextLength)
    {
        if (src.Weight("relative_embedding.weight") is not { } table)
        {
            return null;
        }

        int span = src.Arch<int>(Prefix + "span");
        if (table.Shape.Rank != 2 || table.Shape[0].Fixed < 2L * span || table.Shape[1].Fixed != hidden)
        {
            throw new InvalidDataException($"encoder: relative_embedding.weight {table.Shape} needs at least 2 x {span} rows of {hidden}.");
        }

        var terms = src.Arch(Prefix + "terms", "c2p,p2c").Split(',', '|').Select(t => t.Trim().ToLowerInvariant()).ToHashSet();
        bool c2p = terms.Contains("c2p");
        bool p2c = terms.Contains("p2c");
        if (!c2p && !p2c)
        {
            throw new InvalidDataException("encoder: attention.relative.terms names neither c2p nor p2c.");
        }

        int buckets = src.Arch(Prefix + "buckets", 0);
        int maxDistance = src.Arch(Prefix + "max_distance", contextLength);
        int range = Math.Max(Math.Max(contextLength, span), maxDistance);
        var columns = new long[2 * range + 1];
        for (int d = -range; d <= range; d++)
        {
            long relative = buckets > 0 && maxDistance > 0 ? LogBucket(d, buckets, maxDistance) : d;
            columns[d + range] = Math.Clamp(relative + span, 0, 2L * span - 1);
        }

        return new DisentangledPositions(src, heads, hidden, eps, span, c2p, p2c, columns);
    }

    /// <summary>
    /// DeBERTa-v2's log bucket of the relative position <paramref name="relative"/> (transformers' <c>make_log_bucket_position</c>, in its
    /// float32 arithmetic): distances below half the buckets stay, longer ones grow logarithmically up to <paramref name="maxPosition"/>.
    /// </summary>
    public static long LogBucket(long relative, int buckets, int maxPosition)
    {
        int mid = buckets / 2;
        long abs = relative < mid && relative > -mid ? mid - 1 : Math.Abs(relative);
        if (abs <= mid)
        {
            return relative;
        }

        float logPosition = MathF.Ceiling(MathF.Log(abs / (float)mid) / MathF.Log((float)((maxPosition - 1) / (double)mid)) * (mid - 1)) + mid;
        return (long)logPosition * Math.Sign(relative);
    }

    /// <summary>
    /// Adds the projected relative key / query tables of every layer to <paramref name="weights"/> (derived f32 [heads, 2 span, head size]).
    /// </summary>
    /// <param name="weights">The model's weights, extended in place.</param>
    /// <param name="layers">Layer count.</param>
    public void AddTables(IDictionary<string, WeightInfo> weights, int layers)
    {
        for (int il = 0; il < layers; il++)
        {
            string p = $"layers.{il}.attention.";
            if (ContentToPosition)
            {
                AddTable(weights, p + "relative_keys", p + "pos_k", p + "k");
            }

            if (PositionToContent)
            {
                AddTable(weights, p + "relative_queries", p + "pos_q", p + "q");
            }
        }
    }

    /// <summary>
    /// The head index of every row and head, i32 [T, heads] (row h of every token is h): the ids that make <c>MatMulId</c> multiply head h's rows
    /// with head h's table. <paramref name="rows"/> [T, ...] only gives the row count.
    /// </summary>
    public Value HeadIds(GraphBuilder b, Value rows)
    {
        var iotaBytes = new byte[_heads * 4];
        for (int h = 0; h < _heads; h++)
        {
            BitConverter.TryWriteBytes(iotaBytes.AsSpan(h * 4, 4), (float)h);
        }

        var zeros = b.Scale(b.Slice(rows, 1, 0, 1), 0f);   // [T, 1]
        var iota = b.Constant("relative_head_iota", DataType.F32, new Shape(_heads), iotaBytes);
        return b.Emit1("Cast", [b.Add(zeros, iota)], Attributes.From(("type", "i32")), "relative_head_ids");
    }

    /// <summary>
    /// The [T, heads, 2 · 2 span] bias input of the attention op for one layer: per row and head the c2p row (q · relative keys) then the
    /// p2c row (k · relative queries), both scaled by <paramref name="scale"/>; a missing term contributes a zero row.
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="layer">Layer index.</param>
    /// <param name="q">Queries [T, heads, head size] (unscaled).</param>
    /// <param name="k">Keys [T, heads, head size].</param>
    /// <param name="headIds">The ids of <see cref="HeadIds"/>.</param>
    /// <param name="scale">The score scale, 1 / √(head size · <see cref="ScaleFactor"/>).</param>
    public Value Bias(GraphBuilder b, int layer, Value q, Value k, Value headIds, float scale)
    {
        string p = $"layers.{layer}.attention.";
        // Head h of every row times head h's table [2 span, head size]: MatMulId with the head as the expert, [T, heads, 2 span].
        var c2p = ContentToPosition ? b.Scale(b.Emit1("MatMulId", [q, b.Weight(p + "relative_keys"), headIds], null, $"{p}c2p"), scale) : null;
        var p2c = PositionToContent ? b.Scale(b.Emit1("MatMulId", [k, b.Weight(p + "relative_queries"), headIds], null, $"{p}p2c"), scale) : null;
        return b.Concat(2, c2p ?? b.Scale(p2c!, 0f), p2c ?? b.Scale(c2p!, 0f));
    }

    private void AddTable(IDictionary<string, WeightInfo> weights, string name, string own, string shared)
    {
        string projection = _src.Weight(own + ".weight") is not null ? own : shared;
        var weight = _src.Weight(projection + ".weight") ?? throw new InvalidDataException($"encoder: missing {projection}.weight for {name}.");
        var bias = _src.Weight(projection + ".bias");
        int rows = 2 * Span;
        weights[name] = WeightInfo.Derived(name, DataType.F32, new Shape(_heads, rows, _headDim), () =>
        {
            var e = _embeddings.Value;
            var w = WeightConversions.ReadFloats(weight);
            var bv = bias is null ? null : WeightConversions.ReadFloats(bias);
            var result = new float[_heads * rows * _headDim];
            Parallel.For(0, rows, r =>
            {
                for (int o = 0; o < _hidden; o++)
                {
                    double sum = bv?[o] ?? 0;
                    for (int c = 0; c < _hidden; c++)
                    {
                        sum += (double)e[r * _hidden + c] * w[o * _hidden + c];
                    }

                    // output column o = head (o / head size), dimension (o % head size)
                    result[((o / _headDim) * rows + r) * _headDim + o % _headDim] = (float)sum;
                }
            });
            return Bytes(result);
        });
    }

    /// <summary>The first 2 · span relative embedding rows after their optional LayerNorm.</summary>
    private float[] NormedEmbeddings()
    {
        int rows = 2 * Span;
        var all = WeightConversions.ReadFloats(_src.Weight("relative_embedding.weight")!);
        var e = all.AsSpan(0, rows * _hidden).ToArray();
        if (_src.Weight("relative_embedding_norm.weight") is not { } gamma)
        {
            return e;
        }

        var g = WeightConversions.ReadFloats(gamma);
        var beta = _src.Weight("relative_embedding_norm.bias") is { } bw ? WeightConversions.ReadFloats(bw) : new float[_hidden];
        for (int r = 0; r < rows; r++)
        {
            var row = e.AsSpan(r * _hidden, _hidden);
            double mean = 0;
            foreach (var x in row)
            {
                mean += x;
            }

            mean /= _hidden;
            double variance = 0;
            foreach (var x in row)
            {
                variance += (x - mean) * (x - mean);
            }

            double inv = 1 / Math.Sqrt(variance / _hidden + _eps);
            for (int c = 0; c < _hidden; c++)
            {
                row[c] = (float)((row[c] - mean) * inv * g[c] + beta[c]);
            }
        }

        return e;
    }

    private static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }
}
