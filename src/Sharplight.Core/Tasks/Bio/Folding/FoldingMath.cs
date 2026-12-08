using System.Numerics;

namespace Sharplight.Bio;

/// <summary>
/// Host kernels of the ESMFold folding trunk and structure module (<see cref="EsmFold"/>): row-major f32 matrix products (vectorized, parallel
/// over row blocks), layer norms, activations and softmax over rows. Matrices are flat arrays; a weight multiplied from the right is laid out
/// [K, N] (the transpose of PyTorch's <c>nn.Linear</c> weight, see <see cref="FoldingLinear"/>).
/// </summary>
internal static class FoldingMath
{
    // Rows per parallel work item of the products: large enough to amortize the scheduling, small enough to balance 16-32 threads.
    private const int RowsPerTask = 32;

    /// <summary><paramref name="c"/>[M, N] = <paramref name="a"/>[M, K] · <paramref name="b"/>[K, N] (+ <paramref name="bias"/>[N]), in parallel over tiles.</summary>
    /// <param name="a">The left operand.</param>
    /// <param name="b">The right operand.</param>
    /// <param name="bias">Added to every row, or <see langword="null"/>.</param>
    /// <param name="c">The result (overwritten).</param>
    /// <param name="m">Rows.</param>
    /// <param name="k">Inner extent.</param>
    /// <param name="n">Columns.</param>
    public static void MatMul(float[] a, float[] b, float[]? bias, float[] c, int m, int k, int n)
    {
        int rowBlocks = (m + RowsPerTask - 1) / RowsPerTask;
        // Few rows (the sequence state's L rows against 1024-4096 wide weights): split the columns too, so every thread streams a part of b.
        int w = Vector<float>.Count;
        int columnBlocks = 1;
        while (rowBlocks * columnBlocks < 2 * Environment.ProcessorCount && n / (columnBlocks * 2) >= 16 * w)
        {
            columnBlocks *= 2;
        }

        int columns = (n / columnBlocks + w - 1) / w * w;
        int tiles = rowBlocks * columnBlocks;
        if (tiles <= 1)
        {
            MatMulRows(a, b, bias, c, 0, m, k, n);
            return;
        }

        Parallel.For(0, tiles, tile =>
        {
            int r0 = tile / columnBlocks * RowsPerTask;
            int j0 = tile % columnBlocks * columns;
            MatMulTile(a, b, bias, c, r0, Math.Min(m, r0 + RowsPerTask), j0, Math.Min(n, j0 + columns), k, n);
        });
    }

    /// <summary>Rows [<paramref name="r0"/>, <paramref name="r1"/>) of <see cref="MatMul"/>, on the calling thread.</summary>
    /// <param name="a">The left operand [M, K].</param>
    /// <param name="b">The right operand [K, N].</param>
    /// <param name="bias">Added to every row, or empty.</param>
    /// <param name="c">The result [M, N].</param>
    /// <param name="r0">First row.</param>
    /// <param name="r1">End row (exclusive).</param>
    /// <param name="k">Inner extent.</param>
    /// <param name="n">Columns.</param>
    public static void MatMulRows(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> bias, Span<float> c, int r0, int r1, int k, int n)
        => MatMulTile(a, b, bias, c, r0, r1, 0, n, k, n);

    // Rows [r0, r1) and columns [j0, j1) of the product; j0 is a multiple of the vector width.
    private static void MatMulTile(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> bias, Span<float> c, int r0, int r1, int j0, int j1, int k, int n)
    {
        int w = Vector<float>.Count;
        int vectorEnd = j0 + (j1 - j0) / w * w;
        int r = r0;
        // Four rows at a time share every load of b.
        for (; r + 4 <= r1; r += 4)
        {
            var a0 = a.Slice(r * k, k);
            var a1 = a.Slice((r + 1) * k, k);
            var a2 = a.Slice((r + 2) * k, k);
            var a3 = a.Slice((r + 3) * k, k);
            for (int j = j0; j < vectorEnd; j += w)
            {
                var init = bias.IsEmpty ? Vector<float>.Zero : new Vector<float>(bias.Slice(j));
                Vector<float> c0 = init, c1 = init, c2 = init, c3 = init;
                for (int kk = 0, at = j; kk < k; kk++, at += n)
                {
                    var bk = new Vector<float>(b.Slice(at, w));
                    c0 = Vector.FusedMultiplyAdd(new Vector<float>(a0[kk]), bk, c0);
                    c1 = Vector.FusedMultiplyAdd(new Vector<float>(a1[kk]), bk, c1);
                    c2 = Vector.FusedMultiplyAdd(new Vector<float>(a2[kk]), bk, c2);
                    c3 = Vector.FusedMultiplyAdd(new Vector<float>(a3[kk]), bk, c3);
                }

                c0.CopyTo(c.Slice(r * n + j, w));
                c1.CopyTo(c.Slice((r + 1) * n + j, w));
                c2.CopyTo(c.Slice((r + 2) * n + j, w));
                c3.CopyTo(c.Slice((r + 3) * n + j, w));
            }

            for (int j = vectorEnd; j < j1; j++)
            {
                for (int rr = r; rr < r + 4; rr++)
                {
                    c[rr * n + j] = ScalarDot(a.Slice(rr * k, k), b, j, n) + (bias.IsEmpty ? 0f : bias[j]);
                }
            }
        }

        for (; r < r1; r++)
        {
            var ar = a.Slice(r * k, k);
            for (int j = j0; j < vectorEnd; j += w)
            {
                var acc = bias.IsEmpty ? Vector<float>.Zero : new Vector<float>(bias.Slice(j));
                for (int kk = 0, at = j; kk < k; kk++, at += n)
                {
                    acc = Vector.FusedMultiplyAdd(new Vector<float>(ar[kk]), new Vector<float>(b.Slice(at, w)), acc);
                }

                acc.CopyTo(c.Slice(r * n + j, w));
            }

            for (int j = vectorEnd; j < j1; j++)
            {
                c[r * n + j] = ScalarDot(ar, b, j, n) + (bias.IsEmpty ? 0f : bias[j]);
            }
        }
    }

    // Σ_k a[k] · b[k, j].
    private static float ScalarDot(ReadOnlySpan<float> a, ReadOnlySpan<float> b, int j, int n)
    {
        float sum = 0;
        for (int kk = 0; kk < a.Length; kk++)
        {
            sum += a[kk] * b[kk * n + j];
        }

        return sum;
    }

    /// <summary>The dot product of two equally long spans.</summary>
    /// <param name="x">The first vector.</param>
    /// <param name="y">The second vector.</param>
    public static float Dot(ReadOnlySpan<float> x, ReadOnlySpan<float> y)
    {
        int w = Vector<float>.Count;
        var acc = Vector<float>.Zero;
        int i = 0;
        for (; i + w <= x.Length; i += w)
        {
            acc = Vector.FusedMultiplyAdd(new Vector<float>(x.Slice(i, w)), new Vector<float>(y.Slice(i, w)), acc);
        }

        float sum = Vector.Sum(acc);
        for (; i < x.Length; i++)
        {
            sum += x[i] * y[i];
        }

        return sum;
    }

    /// <summary><paramref name="y"/> += <paramref name="alpha"/> · <paramref name="x"/>.</summary>
    /// <param name="alpha">The factor.</param>
    /// <param name="x">The added vector.</param>
    /// <param name="y">The accumulator.</param>
    public static void Axpy(float alpha, ReadOnlySpan<float> x, Span<float> y)
    {
        int w = Vector<float>.Count;
        var va = new Vector<float>(alpha);
        int i = 0;
        for (; i + w <= x.Length; i += w)
        {
            Vector.FusedMultiplyAdd(va, new Vector<float>(x.Slice(i, w)), new Vector<float>(y.Slice(i, w))).CopyTo(y.Slice(i, w));
        }

        for (; i < x.Length; i++)
        {
            y[i] += alpha * x[i];
        }
    }

    /// <summary>Layer norm of every row of <paramref name="x"/> [rows, C] into <paramref name="y"/> (may be <paramref name="x"/>), in parallel.</summary>
    /// <param name="x">The input.</param>
    /// <param name="y">The output.</param>
    /// <param name="rows">Rows.</param>
    /// <param name="weight">The scale [C].</param>
    /// <param name="bias">The shift [C].</param>
    /// <param name="eps">The variance epsilon.</param>
    public static void LayerNorm(float[] x, float[] y, int rows, float[] weight, float[] bias, float eps)
    {
        int c = weight.Length;
        ForRows(rows, (r0, r1) =>
        {
            for (int r = r0; r < r1; r++)
            {
                LayerNormRow(x.AsSpan(r * c, c), y.AsSpan(r * c, c), weight, bias, eps);
            }
        });
    }

    /// <summary>Layer norm of one row (biased variance, as <c>nn.LayerNorm</c>).</summary>
    /// <param name="x">The row.</param>
    /// <param name="y">The output (may be <paramref name="x"/>).</param>
    /// <param name="weight">The scale.</param>
    /// <param name="bias">The shift.</param>
    /// <param name="eps">The variance epsilon.</param>
    public static void LayerNormRow(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, float eps)
    {
        double mean = 0;
        foreach (float v in x)
        {
            mean += v;
        }

        mean /= x.Length;
        double variance = 0;
        foreach (float v in x)
        {
            double d = v - mean;
            variance += d * d;
        }

        float inv = (float)(1.0 / Math.Sqrt(variance / x.Length + eps));
        float m = (float)mean;
        for (int i = 0; i < x.Length; i++)
        {
            y[i] = (x[i] - m) * inv * weight[i] + bias[i];
        }
    }

    /// <summary>Softmax of <paramref name="x"/> in place.</summary>
    /// <param name="x">The logits; the probabilities on return.</param>
    public static void Softmax(Span<float> x)
    {
        float max = float.NegativeInfinity;
        foreach (float v in x)
        {
            max = Math.Max(max, v);
        }

        float sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            float e = MathF.Exp(x[i] - max);
            x[i] = e;
            sum += e;
        }

        float inv = 1f / sum;
        for (int i = 0; i < x.Length; i++)
        {
            x[i] *= inv;
        }
    }

    /// <summary>The logistic sigmoid.</summary>
    /// <param name="x">The input.</param>
    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    /// <summary>ReLU of every element in place.</summary>
    /// <param name="x">The values.</param>
    public static void Relu(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = Math.Max(x[i], 0f);
        }
    }

    /// <summary><paramref name="y"/> += <paramref name="x"/> elementwise.</summary>
    /// <param name="x">The added values.</param>
    /// <param name="y">The accumulator.</param>
    public static void Add(ReadOnlySpan<float> x, Span<float> y) => Axpy(1f, x, y);

    /// <summary>Runs <paramref name="body"/>(r0, r1) over row ranges of about <see cref="RowsPerTask"/> rows, in parallel.</summary>
    /// <param name="rows">Rows.</param>
    /// <param name="body">The work on rows [r0, r1).</param>
    public static void ForRows(int rows, Action<int, int> body)
    {
        int blocks = (rows + RowsPerTask - 1) / RowsPerTask;
        if (blocks <= 1)
        {
            body(0, rows);
            return;
        }

        Parallel.For(0, blocks, block =>
        {
            int r0 = block * RowsPerTask;
            body(r0, Math.Min(rows, r0 + RowsPerTask));
        });
    }
}
