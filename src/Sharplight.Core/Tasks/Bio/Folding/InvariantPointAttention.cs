using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// AlphaFold's invariant point attention (Algorithm 22; transformers' <c>EsmFoldInvariantPointAttention</c>): per head, scalar query-key products, a
/// bias from the pair representation and the distances of query and key points placed in the residues' frames make the attention weights; the
/// output concatenates the attended scalar values, the attended value points mapped back into the query residue's frame (x, y, z and their norms)
/// and the attended pair rows, projected by <c>linear_out</c>.
/// </summary>
internal sealed class InvariantPointAttention
{
    private readonly int _heads;
    private readonly int _dim;
    private readonly int _qkPoints;
    private readonly int _vPoints;
    private readonly float _epsilon;
    private readonly FoldingLinear _query;
    private readonly FoldingLinear _keyValue;
    private readonly FoldingLinear _queryPoints;
    private readonly FoldingLinear _keyValuePoints;
    private readonly FoldingLinear _pairBias;
    private readonly FoldingLinear _output;
    private readonly float[] _pointWeights;   // softplus(head_weights) · sqrt(1 / (3 · qk_points · 9 / 2))

    /// <summary>Reads the attention's weights.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The module name (<c>esmfold.trunk.structure_module.ipa</c>).</param>
    /// <param name="config">The folding hyper-parameters.</param>
    public InvariantPointAttention(IReadOnlyDictionary<string, WeightInfo> weights, string module, EsmFoldConfig config)
    {
        _heads = config.IpaHeads;
        _dim = config.IpaDim;
        _qkPoints = config.QkPoints;
        _vPoints = config.VPoints;
        _epsilon = config.Epsilon;
        _query = FoldingLinear.Read(weights, module + ".linear_q");
        _keyValue = FoldingLinear.Read(weights, module + ".linear_kv");
        _queryPoints = FoldingLinear.Read(weights, module + ".linear_q_points");
        _keyValuePoints = FoldingLinear.Read(weights, module + ".linear_kv_points");
        _pairBias = FoldingLinear.Read(weights, module + ".linear_b");
        _output = FoldingLinear.Read(weights, module + ".linear_out");
        var headWeights = WeightValues.ReadFloats(weights[module + ".head_weights"]);
        float factor = MathF.Sqrt(1f / (3f * (_qkPoints * 9f / 2f)));
        _pointWeights = [.. headWeights.Select(w => (float)Math.Log(1 + Math.Exp(w)) * factor)];
    }

    /// <summary>The pair bias <c>linear_b</c> of the (normed) pair representation, the same in every block.</summary>
    /// <param name="z">The normed pair representation [L, L, C_z].</param>
    /// <param name="n">L.</param>
    /// <returns>The bias [L, L, H].</returns>
    public float[] PairBias(float[] z, int n) => _pairBias.Apply(z, n * n);

    /// <summary>The attention's update of the single representation.</summary>
    /// <param name="s">The single representation [L, C_s].</param>
    /// <param name="z">The (normed) pair representation [L, L, C_z].</param>
    /// <param name="bias">The pair bias [L, L, H] (<see cref="PairBias"/>).</param>
    /// <param name="rotations">The residues' frame rotations [L, 9].</param>
    /// <param name="translations">The residues' frame translations [L, 3].</param>
    /// <param name="n">L.</param>
    /// <returns>The update [L, C_s].</returns>
    public float[] Run(float[] s, float[] z, float[] bias, float[] rotations, float[] translations, int n)
    {
        int h = _heads, d = _dim, pq = _qkPoints, pv = _vPoints;
        int cz = _pairBias.Inputs;
        var q = _query.Apply(s, n);                 // [n, h, d]
        var kv = _keyValue.Apply(s, n);             // [n, h, 2d]: k, v per head
        var qPoints = GlobalPoints(_queryPoints.Apply(s, n), rotations, translations, n, h * pq);            // [n, h·pq, 3]
        var kvPoints = GlobalPoints(_keyValuePoints.Apply(s, n), rotations, translations, n, h * (pq + pv)); // [n, h·(pq+pv), 3]
        float scalarScale = MathF.Sqrt(1f / (3f * d));
        float biasScale = MathF.Sqrt(1f / 3f);
        int width = h * (d + 4 * pv + cz);
        var concat = new float[n * width];
        Parallel.For(0, n, () => new float[h * n], (i, _, weights) =>
        {
            var row = concat.AsSpan(i * width, width);
            Span<float> point = stackalloc float[3];
            Span<float> local = stackalloc float[3];
            Span<float> global = stackalloc float[3 * pv];
            for (int head = 0; head < h; head++)
            {
                var a = weights.AsSpan(head * n, n);
                var qi = q.AsSpan((i * h + head) * d, d);
                for (int j = 0; j < n; j++)
                {
                    float logit = FoldingMath.Dot(qi, kv.AsSpan((j * h + head) * 2 * d, d)) * scalarScale + biasScale * bias[(i * n + j) * h + head];
                    float distance = 0;
                    for (int p = 0; p < pq; p++)
                    {
                        int qp = ((i * h + head) * pq + p) * 3;
                        int kp = ((j * h + head) * (pq + pv) + p) * 3;
                        for (int e = 0; e < 3; e++)
                        {
                            float diff = qPoints[qp + e] - kvPoints[kp + e];
                            distance += diff * diff;
                        }
                    }

                    a[j] = logit - 0.5f * _pointWeights[head] * distance;
                }

                FoldingMath.Softmax(a);
                // Scalar values [h·d], points x / y / z [h·pv] each, point norms [h·pv], pair rows [h·cz].
                var scalars = row.Slice(head * d, d);
                global.Clear();
                for (int j = 0; j < n; j++)
                {
                    float w = a[j];
                    FoldingMath.Axpy(w, kv.AsSpan((j * h + head) * 2 * d + d, d), scalars);
                    for (int p = 0; p < pv; p++)
                    {
                        int vp = ((j * h + head) * (pq + pv) + pq + p) * 3;
                        for (int e = 0; e < 3; e++)
                        {
                            global[p * 3 + e] += w * kvPoints[vp + e];
                        }
                    }
                }

                for (int p = 0; p < pv; p++)
                {
                    global.Slice(p * 3, 3).CopyTo(point);
                    RigidMath.InvertApply(rotations.AsSpan(i * 9, 9), translations.AsSpan(i * 3, 3), point, local);
                    int at = head * pv + p;
                    row[h * d + at] = local[0];
                    row[h * d + h * pv + at] = local[1];
                    row[h * d + 2 * h * pv + at] = local[2];
                    row[h * d + 3 * h * pv + at] = MathF.Sqrt(local[0] * local[0] + local[1] * local[1] + local[2] * local[2] + _epsilon);
                }
            }

            // The attended pair rows of every head at once: [h, n] · z[i] [n, cz], z[i] read once per four heads instead of an Axpy per head and
            // key (#1920: 0.47 -> 0.42 s per pass at 1000 residues).
            FoldingMath.MatMulRows(weights, z.AsSpan(i * n * cz, n * cz), [], row.Slice(h * (d + 4 * pv), h * cz), 0, h, n, cz);
            return weights;
        }, _ => { });

        return _output.Apply(concat, n);
    }

    // transformers splits the projection's last axis into three thirds (x, y, z) and maps every point into the residue's frame: [n, points, 3].
    private static float[] GlobalPoints(float[] projected, float[] rotations, float[] translations, int n, int points)
    {
        var result = new float[n * points * 3];
        Span<float> local = stackalloc float[3];
        for (int i = 0; i < n; i++)
        {
            var row = projected.AsSpan(i * 3 * points, 3 * points);
            for (int p = 0; p < points; p++)
            {
                local[0] = row[p];
                local[1] = row[points + p];
                local[2] = row[2 * points + p];
                RigidMath.Apply(rotations.AsSpan(i * 9, 9), translations.AsSpan(i * 3, 3), local, result.AsSpan((i * points + p) * 3, 3));
            }
        }

        return result;
    }
}
