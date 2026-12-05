using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The row counts a matmul's batches can have (#1742), so that launch variants for row counts no binding reaches are not compiled. A
/// matmul over <c>rowsPerLead</c> rows per leading row of x (a ViT's 197 tokens per image) only ever sees multiples of it, from one
/// leading row on: the static int8 QDQ ViT-B/16 at batch 1 compiled 51 <c>gemm_cm2</c> + 10 <c>mmvq</c> + 8 <c>matvec</c> + 6
/// <c>gemm_mmq</c> kernels for batches below 197 rows, and the int8 MMA GEMM's tile / split configurations of every row count from 33.
/// LLM graphs (rows = tokens, one per lead) reach every row count and keep all their variants.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The row counts from <paramref name="from"/> to <paramref name="to"/> a matmul over the rows of <paramref name="x"/>
    /// (<paramref name="rowsPerLead"/> rows per leading row) can have: a fixed extent has one, a lone symbol (bound from 1 up to its
    /// extent) the multiples of <paramref name="rowsPerLead"/>. Null when every row count in the range is possible (a lone symbol with one
    /// row per lead) or unknown (an expression).
    /// </summary>
    private static long[]? RowCountsIn(TensorRef x, long rowsPerLead, long from, long to)
    {
        if (x.Symbol is null)
        {
            long only = x.Shape[0] * rowsPerLead;
            return only >= from && only <= to ? [only] : [];
        }

        if (rowsPerLead <= 1 || !SymbolicExpression.Parse(x.Symbol).IsSymbol)
        {
            return null;
        }

        long first = Math.Max(1, (Math.Max(from, 0) + rowsPerLead - 1) / rowsPerLead);
        long last = Math.Min(x.Shape[0], to / rowsPerLead);
        if (first > last)
        {
            return [];
        }

        var counts = new long[last - first + 1];
        for (long lead = first; lead <= last; lead++)
        {
            counts[lead - first] = lead * rowsPerLead;
        }

        return counts;
    }

    /// <summary>True when some batch of the rows of <paramref name="x"/> has from <paramref name="from"/> to <paramref name="to"/> rows.</summary>
    private static bool RowsReach(TensorRef x, long rowsPerLead, long from, long to)
    {
        from = Math.Max(from, Math.Max(1, MinRows(x) * rowsPerLead));
        to = Math.Min(to, x.Shape[0] * rowsPerLead);
        return from <= to && RowCountsIn(x, rowsPerLead, from, to) is not { Length: 0 };
    }

    /// <summary>True when some batch of the planned matmul has from <paramref name="from"/> to <paramref name="to"/> rows.</summary>
    private static bool RowsReach(MatMulPlan p, long from, long to) => RowsReach(p.X, p.RowsPerLead, from, to);

    /// <summary>
    /// The row counts from <paramref name="from"/> to <paramref name="to"/> the planned matmul can have, for loops that probe row counts
    /// (tile heights, K splits): every one in the range when all are possible.
    /// </summary>
    private static IEnumerable<long> ReachableRowCounts(MatMulPlan p, long from, long to)
        => ReachableRowCounts(p.X, p.RowsPerLead, from, to);

    /// <inheritdoc cref="ReachableRowCounts(MatMulPlan, long, long)"/>
    private static IEnumerable<long> ReachableRowCounts(TensorRef x, long rowsPerLead, long from, long to)
    {
        if (RowCountsIn(x, rowsPerLead, from, to) is { } counts)
        {
            return counts;
        }

        long first = Math.Max(from, 1);
        return first > to ? [] : LongRange(first, to);
    }

    /// <summary>
    /// The row counts from <paramref name="from"/> to <paramref name="to"/> the planned matmul can have, or null when there are more than
    /// <see cref="MaxEnumeratedRowCounts"/> (an LLM's prompt rows: every variant is kept).
    /// </summary>
    private static long[]? EnumerableRowCounts(MatMulPlan p, long from, long to)
        => RowCountsIn(p.X, p.RowsPerLead, from, to)
           ?? (to - Math.Max(from, 1) < MaxEnumeratedRowCounts ? [.. ReachableRowCounts(p, from, Math.Min(to, p.X.Shape[0] * p.RowsPerLead))] : null);

    /// <summary>Most row counts <see cref="EnumerableRowCounts"/> lists.</summary>
    private const long MaxEnumeratedRowCounts = 4096;

    private static IEnumerable<long> LongRange(long from, long to)
    {
        for (long rows = from; rows <= to; rows++)
        {
            yield return rows;
        }
    }
}
