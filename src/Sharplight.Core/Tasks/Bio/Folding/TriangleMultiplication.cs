using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// AlphaFold's triangle multiplicative update (Algorithms 11 / 12; transformers' <c>EsmFoldTriangleMultiplicativeUpdate</c>) on the pair representation
/// z [L, L, C]: with zₙ = LayerNorm(z), a = σ(a_g(zₙ)) · a_p(zₙ) and b likewise, outgoing edges give p[i, j] = Σₖ a[i, k] ⊙ b[j, k], incoming edges
/// p[i, j] = Σₖ a[k, i] ⊙ b[k, j]; z += σ(g(zₙ)) ⊙ linear_z(LayerNorm(p)). The sums run as one L × L × L product per channel.
/// </summary>
internal sealed class TriangleMultiplication
{
    private readonly bool _outgoing;
    private readonly FoldingLayerNorm _normIn;
    private readonly FoldingLayerNorm _normOut;
    private readonly FoldingLinear _aProjection;
    private readonly FoldingLinear _aGate;
    private readonly FoldingLinear _bProjection;
    private readonly FoldingLinear _bGate;
    private readonly FoldingLinear _gate;
    private readonly FoldingLinear _output;

    /// <summary>Reads the update's weights.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The module name (<c>...tri_mul_out</c> / <c>...tri_mul_in</c>).</param>
    /// <param name="outgoing">Outgoing (true) or incoming edges.</param>
    public TriangleMultiplication(IReadOnlyDictionary<string, WeightInfo> weights, string module, bool outgoing)
    {
        _outgoing = outgoing;
        _normIn = FoldingLayerNorm.Read(weights, module + ".layer_norm_in");
        _normOut = FoldingLayerNorm.Read(weights, module + ".layer_norm_out");
        _aProjection = FoldingLinear.Read(weights, module + ".linear_a_p");
        _aGate = FoldingLinear.Read(weights, module + ".linear_a_g");
        _bProjection = FoldingLinear.Read(weights, module + ".linear_b_p");
        _bGate = FoldingLinear.Read(weights, module + ".linear_b_g");
        _gate = FoldingLinear.Read(weights, module + ".linear_g");
        _output = FoldingLinear.Read(weights, module + ".linear_z");
    }

    /// <summary>Adds the update to <paramref name="z"/> [L, L, C].</summary>
    /// <param name="z">The pair representation, updated in place.</param>
    /// <param name="n">L.</param>
    public void AddTo(float[] z, int n)
    {
        int c = _normIn.Channels;
        int rows = n * n;
        long plane = (long)n * n;
        var normed = _normIn.Apply(z, rows);
        // Channel-major operands of the per-channel products P_c = X_c · Y_c (see the summary for the index maps).
        var x = new float[c * plane];
        var y = new float[c * plane];
        FoldingMath.ForRows(rows, (r0, r1) =>
        {
            int count = r1 - r0;
            var src = normed.AsSpan(r0 * c, count * c);
            var ap = new float[count * c];
            var ag = new float[count * c];
            var bp = new float[count * c];
            var bg = new float[count * c];
            _aProjection.ApplyRows(src, ap, 0, count);
            _aGate.ApplyRows(src, ag, 0, count);
            _bProjection.ApplyRows(src, bp, 0, count);
            _bGate.ApplyRows(src, bg, 0, count);
            for (int r = 0; r < count; r++)
            {
                int u = (r0 + r) / n;
                int v = (r0 + r) % n;
                long aIndex = _outgoing ? (long)u * n + v : (long)v * n + u;
                long bIndex = _outgoing ? (long)v * n + u : (long)u * n + v;
                for (int ch = 0; ch < c; ch++)
                {
                    int e = r * c + ch;
                    x[ch * plane + aIndex] = FoldingMath.Sigmoid(ag[e]) * ap[e];
                    y[ch * plane + bIndex] = FoldingMath.Sigmoid(bg[e]) * bp[e];
                }
            }
        });

        var products = new float[c * plane];
        Parallel.For(0, c, ch =>
        {
            var offset = ch * plane;
            FoldingMath.MatMulRows(x.AsSpan((int)offset, (int)plane), y.AsSpan((int)offset, (int)plane), default,
                products.AsSpan((int)offset, (int)plane), 0, n, n, n);
        });

        FoldingMath.ForRows(rows, (r0, r1) =>
        {
            int count = r1 - r0;
            var p = new float[count * c];
            for (int r = 0; r < count; r++)
            {
                for (int ch = 0; ch < c; ch++)
                {
                    p[r * c + ch] = products[ch * plane + r0 + r];
                }

                _normOut.ApplyRow(p.AsSpan(r * c, c), p.AsSpan(r * c, c));
            }

            var update = new float[count * c];
            var gate = new float[count * c];
            _output.ApplyRows(p, update, 0, count);
            _gate.ApplyRows(normed.AsSpan(r0 * c, count * c), gate, 0, count);
            var target = z.AsSpan(r0 * c, count * c);
            for (int e = 0; e < count * c; e++)
            {
                target[e] += update[e] * FoldingMath.Sigmoid(gate[e]);
            }
        });
    }
}
