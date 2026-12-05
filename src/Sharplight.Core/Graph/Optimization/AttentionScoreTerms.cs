using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// The additive terms <see cref="AttentionFusion"/> finds on attention scores besides masks: a constant per-head relative position bias
/// that depends only on the distance of key and query row (T5's bucketed bias, folded to a [1, H, S, S] tensor by the exporter), which
/// becomes the fused op's <c>position_bias</c> / <c>position_bias_range</c>, and DeBERTa's disentangled c2p / p2c terms written out as
/// <c>GatherElements(BatchMatMul(Q or K, relative tableᵀ), constant columns)</c>, which become its <see cref="DisentangledAttention"/> bias.
/// </summary>
internal static class AttentionScoreTerms
{
    /// <summary>Largest bias tensor read on the host to recognise a distance bias.</summary>
    private const long MaxBiasElements = 1L << 24;

    /// <summary>
    /// One disentangled term: <c>GatherElements(Product, Index)</c> along the last axis (transposed for p2c), optionally divided or multiplied by a
    /// one-element constant (<see cref="ScaleNode"/>). <see cref="Columns"/>[d + R] is the gathered column of the scores' query row i and key row j
    /// at distance d = i − j (R = rows − 1).
    /// </summary>
    public sealed record Gathered(Node Product, bool Transposed, Node? ScaleNode, long Width, long[] Columns);

    /// <summary>
    /// The addends of <paramref name="term"/>: through Add nodes (each operand broadcasts to the scores anyway), without one-element zero constants.
    /// </summary>
    public static void Addends(Value term, List<Value> into, int depth = 0)
    {
        if (term.Producer is { Op.Name: "Add", Inputs.Length: 2 } add && add.Writes.Length == 0 && depth < 8)
        {
            Addends(add.Inputs[0], into, depth + 1);
            Addends(add.Inputs[1], into, depth + 1);
            return;
        }

        if (!PatternValues.IsScalar(term, 0))
        {
            into.Add(term);
        }
    }

    /// <summary>
    /// The per-head relative position bias table (float[heads · (2R + 1)], <see cref="StandardOps.CachedAttention"/>'s <c>position_bias</c>)
    /// of a constant or float weight [.., heads, rows, rows] (leading axes 1, broadcast to the scores [1, heads, rows, rows]) whose every head depends only on the distance key row − query
    /// row, with R the smallest range beyond which the values stay those of ±R; null when <paramref name="bias"/> is not such a tensor.
    /// </summary>
    public static (float[] Table, int Range)? DistanceBias(Value bias, long heads, long rows)
    {
        if (bias.Type != DataType.F32 || bias.Rank < 3 || !GraphFacts.IsFullyStatic(bias.Shape) || bias.Shape[-1].Fixed != rows || bias.Shape[-2].Fixed != rows
            || bias.Shape.Elements() > MaxBiasElements)
        {
            return null;
        }

        // Head-invariant masks ([.., 1, S, S]) stay masks; only a tensor with one matrix per head is read.
        long biasHeads = bias.Shape[-3].Fixed;
        if (biasHeads != heads || heads == 1 || bias.Shape.Dims.SkipLast(3).Any(d => d.Fixed != 1) || Values(bias) is not { } read)
        {
            return null;
        }

        var values = read();
        long span = 2 * rows - 1;
        var byDistance = new float[biasHeads * span];
        for (long h = 0; h < biasHeads; h++)
        {
            for (long i = 0; i < rows; i++)
            {
                for (long j = 0; j < rows; j++)
                {
                    float value = values[(h * rows + i) * rows + j];
                    long slot = h * span + j - i + rows - 1;
                    if (i == 0 || j == 0)
                    {
                        byDistance[slot] = value;
                    }
                    else if (BitConverter.SingleToInt32Bits(byDistance[slot]) != BitConverter.SingleToInt32Bits(value))
                    {
                        return null;
                    }
                }
            }
        }

        // Distances beyond ±R share the value of ±R (the op clamps): the smallest such R over all heads.
        int range = 0;
        for (long h = 0; h < biasHeads; h++)
        {
            var f = byDistance.AsSpan((int)(h * span), (int)span);
            int positive = (int)rows - 1;
            while (positive > 0 && f[positive - 1 + (int)rows - 1] == f[(int)rows - 1 + (int)rows - 1])
            {
                positive--;
            }

            int negative = (int)rows - 1;
            while (negative > 0 && f[(int)rows - 1 - (negative - 1)] == f[0])
            {
                negative--;
            }

            range = Math.Max(range, Math.Max(positive, negative));
        }

        int width = 2 * range + 1;
        var table = new float[heads * width];
        for (long h = 0; h < heads; h++)
        {
            for (int d = -range; d <= range; d++)
            {
                table[h * width + d + range] = byDistance[h * span + d + rows - 1];
            }
        }

        return (table, range);
    }

    /// <summary>
    /// The disentangled term <paramref name="term"/> of self-attention scores over <paramref name="rows"/> rows, or null: an optional
    /// one-element <c>Div</c> / <c>Mul</c> and an optional transposition of the last two axes around
    /// <c>GatherElements(BatchMatMul(x, ·), index, axis = -1)</c> whose constant index depends only on the distance of the gathered row and
    /// column.
    /// </summary>
    public static Gathered? Gather(Value term, long rows)
    {
        Node? scale = null;
        bool transposed = false;
        var x = term;
        for (int depth = 0; depth < 3; depth++)
        {
            if (x.Producer is { Op.Name: "Div" or "Mul", Inputs.Length: 2 } s && scale is null && PatternValues.ScalarOperand(s, out int other) is not null
                && (s.Op.Name == "Mul" || other == 0))
            {
                scale = s;
                x = s.Inputs[other];
            }
            else if (x.Producer is { Op.Name: "Permute" } p && !transposed && IsLastTwoSwap(p.Attributes.Get<int[]>("perm")))
            {
                transposed = true;
                x = p.Inputs[0];
            }
            else
            {
                break;
            }
        }

        if (x.Producer is not { Op.Name: "GatherElements", Inputs.Length: 2 } gather || x.Rank < 2
            || gather.Attributes.Get("axis", 0) is var axis && axis != -1 && axis != x.Rank - 1
            || gather.Inputs[0].Producer is not { Op.Name: "BatchMatMul" } product || product.Writes.Length > 0
            || product.Output.Rank != x.Rank || product.Output.Shape[-1].IsSymbolic || x.Shape[-1] != Dim.Of(rows) || x.Shape[-2] != Dim.Of(rows)
            || product.Output.Shape[-2] != Dim.Of(rows) || HostTensor.Of(gather.Inputs[1]) is not { } index
            || index.Type != DataType.I32 && index.Type != DataType.I64 || index.Dims.Length != x.Rank)
        {
            return null;
        }

        long width = product.Output.Shape[-1].Fixed;
        var columns = DistanceColumns(index, rows, width);
        if (columns is null)
        {
            return null;
        }

        // Gathered element [a, b] reads column f(a − b). Not transposed: the scores' [i, j] is that of a = i, b = j; transposed a = j, b = i.
        if (transposed)
        {
            Array.Reverse(columns);
        }

        return new Gathered(product, transposed, scale, width, columns);
    }

    /// <summary>
    /// For an index [.., rows, rows] (the same matrix for every leading entry) with entries in [0, width) that depend only on a − b: the
    /// entries by distance, [d + rows − 1] for d = a − b; null otherwise.
    /// </summary>
    private static long[]? DistanceColumns(HostTensor index, long rows, long width)
    {
        long matrix = rows * rows;
        if (index.Dims[^1] != rows || index.Dims[^2] != rows)
        {
            return null;
        }

        long Read(long i) => index.Type == DataType.I32 ? BitConverter.ToInt32(index.Data, (int)(i * 4)) : BitConverter.ToInt64(index.Data, (int)(i * 8));

        var columns = new long[2 * rows - 1];
        for (long a = 0; a < rows; a++)
        {
            for (long b = 0; b < rows; b++)
            {
                long value = Read(a * rows + b);
                long slot = a - b + rows - 1;
                if (value < 0 || value >= width)
                {
                    return null;
                }

                if (a == 0 || b == 0)
                {
                    columns[slot] = value;
                }
                else if (columns[slot] != value)
                {
                    return null;
                }
            }
        }

        for (long i = matrix; i < index.Elements; i++)
        {
            if (Read(i) != Read(i % matrix))
            {
                return null;
            }
        }

        return columns;
    }

    private static bool IsLastTwoSwap(int[] perm)
    {
        int n = perm.Length;
        if (n < 2 || perm[n - 1] != n - 2 || perm[n - 2] != n - 1)
        {
            return false;
        }

        for (int i = 0; i < n - 2; i++)
        {
            if (perm[i] != i)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>A reader of the float values of a constant or a dense float weight, or null.</summary>
    private static Func<float[]>? Values(Value v)
    {
        if (HostTensor.Of(v) is { } t && HostTensor.IsFloatLike(t.Type))
        {
            return () =>
            {
                var values = new float[t.Elements];
                for (long i = 0; i < values.Length; i++)
                {
                    values[i] = t.ReadFloat(i);
                }

                return values;
            };
        }

        if (v.Kind == ValueKind.Weight && v.Weight is { InputOrder: null, Codebook: null } w && WeightValues.IsFloat(w.Type))
        {
            return () => WeightValues.ReadFloats(w);
        }

        return null;
    }
}
