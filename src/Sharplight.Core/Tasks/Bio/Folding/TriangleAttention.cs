using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// AlphaFold's triangle attention (Algorithms 13 / 14; transformers' <c>EsmFoldTriangleAttention</c>) on the pair representation z [L, L, C]: around the
/// starting node, every row i of x = LayerNorm(z) attends over its columns, query j to key k, with the bias b[h, j, k] = linear(x)[j, k, h] shared by
/// all rows and a sigmoid gate on the output; around the ending node the same runs on the transpose. All residues are valid (single sequence), so
/// there is no mask bias.
/// </summary>
internal sealed class TriangleAttention
{
    private readonly bool _starting;
    private readonly int _heads;
    private readonly int _headWidth;
    private readonly FoldingLayerNorm _norm;
    private readonly FoldingLinear _bias;
    private readonly FoldingLinear _query;
    private readonly FoldingLinear _key;
    private readonly FoldingLinear _value;
    private readonly FoldingLinear _gate;
    private readonly FoldingLinear _output;

    /// <summary>Reads the attention's weights.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The module name (<c>...tri_att_start</c> / <c>...tri_att_end</c>).</param>
    /// <param name="starting">Around the starting (true) or the ending node.</param>
    /// <param name="headWidth">Channels per head.</param>
    public TriangleAttention(IReadOnlyDictionary<string, WeightInfo> weights, string module, bool starting, int headWidth)
    {
        _starting = starting;
        _norm = FoldingLayerNorm.Read(weights, module + ".layer_norm");
        _bias = FoldingLinear.Read(weights, module + ".linear");
        _query = FoldingLinear.Read(weights, module + ".mha.linear_q");
        _key = FoldingLinear.Read(weights, module + ".mha.linear_k");
        _value = FoldingLinear.Read(weights, module + ".mha.linear_v");
        _gate = FoldingLinear.Read(weights, module + ".mha.linear_g");
        _output = FoldingLinear.Read(weights, module + ".mha.linear_o");
        _heads = _bias.Outputs;
        _headWidth = headWidth;
        if (_query.Outputs != _heads * headWidth)
        {
            throw new InvalidDataException($"ESMFold: {module} has {_query.Outputs} query channels for {_heads} heads of {headWidth}.");
        }
    }

    /// <summary>Adds the attention's output to <paramref name="z"/> [L, L, C].</summary>
    /// <param name="z">The pair representation, updated in place.</param>
    /// <param name="n">L.</param>
    public void AddTo(float[] z, int n)
    {
        int c = _norm.Channels;
        int rows = n * n;
        int hd = _heads * _headWidth;
        var x = _starting ? _norm.Apply(z, rows) : _norm.Apply(Transpose(z, n, c), rows);
        var bias = _bias.Apply(x, rows);           // [j, k, h]
        var q = _query.Apply(x, rows);             // [i, j, h·d]
        var k = _key.Apply(x, rows);
        var v = _value.Apply(x, rows);
        var g = _gate.Apply(x, rows);
        float scale = 1f / MathF.Sqrt(_headWidth);
        var headBias = new float[_heads * rows];   // [h, j, k]
        for (int e = 0; e < rows; e++)
        {
            for (int h = 0; h < _heads; h++)
            {
                headBias[h * rows + e] = bias[e * _heads + h];
            }
        }

        var o = new float[(long)rows * hd];
        Parallel.For(0, n, () => (Q: new float[n * _headWidth], Kt: new float[_headWidth * n], V: new float[n * _headWidth], Logits: new float[n * n], Out: new float[n * _headWidth]),
            (i, _, s) =>
            {
                for (int h = 0; h < _heads; h++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        long row = ((long)i * n + j) * hd + h * _headWidth;
                        for (int d = 0; d < _headWidth; d++)
                        {
                            s.Q[j * _headWidth + d] = q[row + d] * scale;
                            s.Kt[d * n + j] = k[row + d];
                            s.V[j * _headWidth + d] = v[row + d];
                        }
                    }

                    FoldingMath.MatMulRows(s.Q, s.Kt, default, s.Logits, 0, n, _headWidth, n);
                    var hb = headBias.AsSpan(h * rows, rows);
                    for (int j = 0; j < n; j++)
                    {
                        var logits = s.Logits.AsSpan(j * n, n);
                        FoldingMath.Add(hb.Slice(j * n, n), logits);
                        FoldingMath.Softmax(logits);
                    }

                    FoldingMath.MatMulRows(s.Logits, s.V, default, s.Out, 0, n, n, _headWidth);
                    for (int j = 0; j < n; j++)
                    {
                        long row = ((long)i * n + j) * hd + h * _headWidth;
                        for (int d = 0; d < _headWidth; d++)
                        {
                            o[row + d] = s.Out[j * _headWidth + d] * FoldingMath.Sigmoid(g[row + d]);
                        }
                    }
                }

                return s;
            }, _ => { });

        var update = _output.Apply(o, rows);
        if (!_starting)
        {
            update = Transpose(update, n, c);
        }

        FoldingMath.Add(update, z);
    }

    // [i, j, C] → [j, i, C].
    private static float[] Transpose(float[] z, int n, int c)
    {
        var t = new float[z.Length];
        Parallel.For(0, n, i =>
        {
            for (int j = 0; j < n; j++)
            {
                z.AsSpan((i * n + j) * c, c).CopyTo(t.AsSpan((j * n + i) * c, c));
            }
        });
        return t;
    }
}
