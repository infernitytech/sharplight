using System.Numerics;
using System.Runtime.InteropServices;

namespace Sharplight.Bio;

/// <summary>
/// The host side of ESM's contact-prediction head: from every attention channel's queries and keys (the <see cref="Models.WellKnown.PredictContactsGraph"/>'s
/// <see cref="Models.WellKnown.AttentionQueriesKeysOutput"/> rows) the attention probabilities of the residue rows (softmax over all keys,
/// special tokens included), cut to the residue block, symmetrized (A + Aᵀ) and corrected for the average product (A − a_i·a_j / Σa, a the row
/// sums), then weighted per channel by the logistic regression and squashed by a sigmoid. That is transformers' <c>EsmContactPredictionHead</c>
/// on one unpadded sequence. Channels run in parallel; each needs residues² floats of scratch.
/// </summary>
internal static class BioContactHead
{
    /// <summary>Computes the residues × residues contact probabilities into <paramref name="destination"/>.</summary>
    /// <param name="rows">The graph output: <paramref name="tokens"/> rows of channels · 2·D floats (per channel D scaled query values, then D key values).</param>
    /// <param name="tokens">The sequence's tokens (special tokens included).</param>
    /// <param name="weights">The regression weight, one per channel.</param>
    /// <param name="bias">The regression bias.</param>
    /// <param name="first">The first residue token.</param>
    /// <param name="count">The residue tokens.</param>
    /// <param name="destination">count² floats, row-major.</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public static void Compute(ReadOnlyMemory<float> rows, int tokens, ReadOnlyMemory<float> weights, float bias, int first, int count, Memory<float> destination)
    {
        int channels = weights.Length;
        if (tokens <= 0 || channels == 0 || rows.Length % tokens != 0 || rows.Length / tokens % (2 * channels) != 0)
        {
            throw new ArgumentException($"{rows.Length} floats are not {tokens} rows of {channels} channels of queries and keys.", nameof(rows));
        }

        if (first < 0 || count < 0 || first + count > tokens || destination.Length != count * count)
        {
            throw new ArgumentException($"The residues [{first}, {first + count}) or the destination ({destination.Length} floats) do not fit {tokens} tokens.", nameof(destination));
        }

        int width = rows.Length / tokens;
        int dim = width / (2 * channels);
        var sum = new double[count * count];
        var gate = new object();
        Parallel.For(0, channels,
            () => new Scratch(count, tokens),
            (channel, _, scratch) =>
            {
                AddChannel(rows.Span, width, dim, channel, weights.Span[channel], first, count, tokens, scratch);
                return scratch;
            },
            scratch =>
            {
                lock (gate)
                {
                    for (int i = 0; i < sum.Length; i++)
                    {
                        sum[i] += scratch.Sum[i];
                    }
                }
            });

        var output = destination.Span;
        for (int i = 0; i < sum.Length; i++)
        {
            output[i] = (float)(1 / (1 + Math.Exp(-(sum[i] + bias))));
        }
    }

    // One channel: probabilities of the residue rows, symmetrized and APC-corrected, added to the scratch sum with the channel's weight.
    private static void AddChannel(ReadOnlySpan<float> rows, int width, int dim, int channel, float weight, int first, int count, int tokens, Scratch scratch)
    {
        var a = scratch.Map;
        var scores = scratch.Scores;
        int offset = channel * 2 * dim;
        for (int r = 0; r < count; r++)
        {
            var q = rows.Slice((first + r) * width + offset, dim);
            float max = float.NegativeInfinity;
            for (int j = 0; j < tokens; j++)
            {
                scores[j] = Dot(q, rows.Slice(j * width + offset + dim, dim));
                max = Math.Max(max, scores[j]);
            }

            double total = 0;
            for (int j = 0; j < tokens; j++)
            {
                total += Math.Exp(scores[j] - max);
            }

            for (int s = 0; s < count; s++)
            {
                a[r * count + s] = Math.Exp(scores[first + s] - max) / total;
            }
        }

        // Symmetrize in place and take the row sums (= column sums).
        var sums = scratch.RowSums;
        Array.Clear(sums);
        for (int r = 0; r < count; r++)
        {
            for (int s = r; s < count; s++)
            {
                double v = a[r * count + s] + a[s * count + r];
                a[r * count + s] = v;
                a[s * count + r] = v;
            }
        }

        double all = 0;
        for (int r = 0; r < count; r++)
        {
            double rowSum = 0;
            for (int s = 0; s < count; s++)
            {
                rowSum += a[r * count + s];
            }

            sums[r] = rowSum;
            all += rowSum;
        }

        for (int r = 0; r < count; r++)
        {
            double scaled = all == 0 ? 0 : sums[r] / all;
            for (int s = 0; s < count; s++)
            {
                scratch.Sum[r * count + s] += weight * (a[r * count + s] - scaled * sums[s]);
            }
        }
    }

    private static float Dot(ReadOnlySpan<float> x, ReadOnlySpan<float> y)
    {
        int i = 0;
        float total = 0;
        if (Vector.IsHardwareAccelerated && x.Length >= Vector<float>.Count)
        {
            var acc = Vector<float>.Zero;
            var xv = MemoryMarshal.Cast<float, Vector<float>>(x);
            var yv = MemoryMarshal.Cast<float, Vector<float>>(y);
            for (int v = 0; v < xv.Length; v++)
            {
                acc += xv[v] * yv[v];
            }

            total = Vector.Sum(acc);
            i = xv.Length * Vector<float>.Count;
        }

        for (; i < x.Length; i++)
        {
            total += x[i] * y[i];
        }

        return total;
    }

    private sealed class Scratch(int count, int tokens)
    {
        public double[] Sum { get; } = new double[count * count];

        public double[] Map { get; } = new double[count * count];

        public double[] RowSums { get; } = new double[count];

        public float[] Scores { get; } = new float[tokens];
    }
}
