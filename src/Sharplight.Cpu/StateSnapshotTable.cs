using Sharplight.Graph;

namespace Sharplight.Cpu;

/// <summary>
/// The snapshots table [U, 4] of a recurrent op in snapshot form (see <see cref="RecurrentSnapshots"/>): per run the rows after which the
/// op also stores the state, and the state rows it stores them into (two snapshots, the second after the first).
/// </summary>
internal sealed unsafe class StateSnapshotTable(TRef table)
{
    /// <summary>
    /// Run <paramref name="u"/>'s snapshots, checked against the run's <paramref name="count"/> rows and the state's
    /// <paramref name="stateRows"/> rows.
    /// </summary>
    /// <exception cref="InvalidOperationException">A row is out of range, or the second snapshot does not come after the first.</exception>
    public RunSnapshots At(long u, long count, long stateRows, string op)
    {
        int* p = (int*)table.P + u * RecurrentSnapshots.Columns;
        var (k1, row1) = Check(p[0], p[1]);
        var (k2, row2) = Check(p[2], p[3]);
        if (k2 > 0 && (k1 <= 0 || k2 <= k1 || row2 == row1))
        {
            throw new InvalidOperationException($"{op}: bad snapshots of run {u}: {k1} rows into state row {row1}, then {k2} into {row2}.");
        }

        return new RunSnapshots(k1, row1, k2, row2);

        (int, long) Check(int k, int row)
        {
            if (k <= 0)
            {
                return (0, 0);
            }

            if (k > count || (uint)row >= (ulong)stateRows)
            {
                throw new InvalidOperationException($"{op}: bad snapshot row {u}: {k} of {count} rows into state row {row} of {stateRows}.");
            }

            return (k, row);
        }
    }
}
