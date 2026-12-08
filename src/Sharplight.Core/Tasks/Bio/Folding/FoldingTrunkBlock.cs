using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// One of ESMFold's folding trunk blocks (transformers' <c>EsmFoldTriangularSelfAttentionBlock</c>) on the sequence state s [L, C_s] and the pair state
/// z [L, L, C_z]: gated self-attention over s with a per-head bias from z (<c>pair_to_sequence</c>) and an MLP; z += <c>sequence_to_pair</c>(s) (outer
/// product and difference of two projections); the triangle multiplications (outgoing, incoming), the triangle attentions (starting, ending node) and
/// the pair MLP, each added to z.
/// </summary>
internal sealed class FoldingTrunkBlock
{
    private readonly int _sequenceHeadWidth;
    private readonly FoldingLayerNorm _sequenceNorm;
    private readonly FoldingLinear _qkv;
    private readonly FoldingLinear _sequenceGate;
    private readonly FoldingLinear _sequenceOutput;
    private readonly FoldingLayerNorm _pairBiasNorm;
    private readonly FoldingLinear _pairBias;
    private readonly FoldingResidualMlp _sequenceMlp;
    private readonly FoldingLayerNorm _toPairNorm;
    private readonly FoldingLinear _toPairProjection;
    private readonly FoldingLinear _toPairOutput;
    private readonly TriangleMultiplication _outgoing;
    private readonly TriangleMultiplication _incoming;
    private readonly TriangleAttention _starting;
    private readonly TriangleAttention _ending;
    private readonly FoldingResidualMlp _pairMlp;

    /// <summary>Reads the block's weights.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The block's name (<c>esmfold.trunk.blocks.N</c>).</param>
    /// <param name="config">The folding hyper-parameters.</param>
    public FoldingTrunkBlock(IReadOnlyDictionary<string, WeightInfo> weights, string module, EsmFoldConfig config)
    {
        _sequenceHeadWidth = config.SequenceHeadWidth;
        _sequenceNorm = FoldingLayerNorm.Read(weights, module + ".layernorm_1");
        _qkv = FoldingLinear.Read(weights, module + ".seq_attention.proj");
        _sequenceGate = FoldingLinear.Read(weights, module + ".seq_attention.g_proj");
        _sequenceOutput = FoldingLinear.Read(weights, module + ".seq_attention.o_proj");
        _pairBiasNorm = FoldingLayerNorm.Read(weights, module + ".pair_to_sequence.layernorm");
        _pairBias = FoldingLinear.Read(weights, module + ".pair_to_sequence.linear");
        _sequenceMlp = new FoldingResidualMlp(weights, module + ".mlp_seq");
        _toPairNorm = FoldingLayerNorm.Read(weights, module + ".sequence_to_pair.layernorm");
        _toPairProjection = FoldingLinear.Read(weights, module + ".sequence_to_pair.proj");
        _toPairOutput = FoldingLinear.Read(weights, module + ".sequence_to_pair.o_proj");
        _outgoing = new TriangleMultiplication(weights, module + ".tri_mul_out", outgoing: true);
        _incoming = new TriangleMultiplication(weights, module + ".tri_mul_in", outgoing: false);
        _starting = new TriangleAttention(weights, module + ".tri_att_start", starting: true, config.PairwiseHeadWidth);
        _ending = new TriangleAttention(weights, module + ".tri_att_end", starting: false, config.PairwiseHeadWidth);
        _pairMlp = new FoldingResidualMlp(weights, module + ".mlp_pair");
    }

    /// <summary>Runs the block, updating <paramref name="s"/> and <paramref name="z"/> in place.</summary>
    /// <param name="s">The sequence state [L, C_s].</param>
    /// <param name="z">The pair state [L, L, C_z].</param>
    /// <param name="n">L.</param>
    public void Run(float[] s, float[] z, int n)
    {
        UpdateSequence(s, z, n);
        AddSequenceToPair(s, z, n);
        _outgoing.AddTo(z, n);
        _incoming.AddTo(z, n);
        _starting.AddTo(z, n);
        _ending.AddTo(z, n);
        _pairMlp.AddTo(z, n * n);
    }

    // s += o_proj(σ(g_proj(y)) ⊙ attention(y, bias)), y = LayerNorm(s); then the sequence MLP.
    private void UpdateSequence(float[] s, float[] z, int n)
    {
        int cs = _sequenceNorm.Channels;
        int heads = cs / _sequenceHeadWidth;
        int d = _sequenceHeadWidth;
        var bias = _pairBias.Apply(_pairBiasNorm.Apply(z, n * n), n * n);   // [i, j, h]
        var y = _sequenceNorm.Apply(s, n);
        var qkv = _qkv.Apply(y, n);                                          // [n, h, 3·d]: q, k, v per head
        var gate = _sequenceGate.Apply(y, n);
        var attended = new float[n * cs];
        float scale = 1f / MathF.Sqrt(d);
        Parallel.For(0, heads, () => (Q: new float[n * d], Kt: new float[d * n], V: new float[n * d], Logits: new float[n * n], Out: new float[n * d]),
            (h, _, t) =>
            {
                for (int i = 0; i < n; i++)
                {
                    int row = i * 3 * cs + h * 3 * d;
                    for (int e = 0; e < d; e++)
                    {
                        t.Q[i * d + e] = qkv[row + e] * scale;
                        t.Kt[e * n + i] = qkv[row + d + e];
                        t.V[i * d + e] = qkv[row + 2 * d + e];
                    }
                }

                FoldingMath.MatMulRows(t.Q, t.Kt, default, t.Logits, 0, n, d, n);
                for (int i = 0; i < n; i++)
                {
                    var logits = t.Logits.AsSpan(i * n, n);
                    for (int j = 0; j < n; j++)
                    {
                        logits[j] += bias[(i * n + j) * heads + h];
                    }

                    FoldingMath.Softmax(logits);
                }

                FoldingMath.MatMulRows(t.Logits, t.V, default, t.Out, 0, n, n, d);
                for (int i = 0; i < n; i++)
                {
                    for (int e = 0; e < d; e++)
                    {
                        int at = i * cs + h * d + e;
                        attended[at] = t.Out[i * d + e] * FoldingMath.Sigmoid(gate[at]);
                    }
                }

                return t;
            }, _ => { });

        FoldingMath.Add(_sequenceOutput.Apply(attended, n), s);
        _sequenceMlp.AddTo(s, n);
    }

    // z[i, j] += o_proj(cat(q[j] ⊙ k[i], q[j] − k[i])) with q, k the halves of proj(LayerNorm(s)).
    private void AddSequenceToPair(float[] s, float[] z, int n)
    {
        var projected = _toPairProjection.Apply(_toPairNorm.Apply(s, n), n);
        int inner = _toPairProjection.Outputs / 2;
        int cz = _toPairOutput.Outputs;
        FoldingMath.ForRows(n * n, (r0, r1) =>
        {
            int count = r1 - r0;
            var features = new float[count * 2 * inner];
            for (int r = 0; r < count; r++)
            {
                int i = (r0 + r) / n;
                int j = (r0 + r) % n;
                var q = projected.AsSpan(j * 2 * inner, inner);
                var k = projected.AsSpan(i * 2 * inner + inner, inner);
                var f = features.AsSpan(r * 2 * inner, 2 * inner);
                for (int e = 0; e < inner; e++)
                {
                    f[e] = q[e] * k[e];
                    f[inner + e] = q[e] - k[e];
                }
            }

            var update = new float[count * cz];
            _toPairOutput.ApplyRows(features, update, 0, count);
            FoldingMath.Add(update, z.AsSpan(r0 * cz, count * cz));
        });
    }
}
