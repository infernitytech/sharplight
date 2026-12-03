using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm;

/// <summary>
/// Fills the inputs of a decode graph that computes only some rows in its last layers (<see cref="InputRole.PrunedRows"/>, #1317): per run the
/// rows from its first output row to its end, or every row when the runtime reads the hidden states of all rows. Rewrites the output rows into
/// the pruned rows' coordinates. One instance per runtime (its buffers are reused).
/// </summary>
internal sealed class PrunedRowInputs
{
    private readonly Value? _rows;
    private readonly Value? _positions;
    private readonly Value? _sequenceRows;
    private readonly Value? _sequenceRuns;
    private readonly Value? _lookahead;
    private readonly int _positionAxes;
    private int[] _lookBuf = [], _rowBuf = [], _positionBuf = [], _sequenceRowBuf = [], _sequenceRunBuf = [], _start = [], _first = [];

    private PrunedRowInputs(int positionAxes, Value? rows = null, Value? positions = null, Value? sequenceRows = null, Value? sequenceRuns = null,
        Value? lookahead = null)
    {
        _lookahead = lookahead;
        _positionAxes = positionAxes;
        _rows = rows;
        _positions = positions;
        _sequenceRows = sequenceRows;
        _sequenceRuns = sequenceRuns;
    }

    /// <summary>The filler of <paramref name="graph"/>'s pruned-row inputs, or null when it has none.</summary>
    /// <param name="graph">The compiled graph.</param>
    public static PrunedRowInputs? For(ComputeGraph graph)
    {
        if (graph.TryInput(InputRole.PrunedRows) is not { } rows)
        {
            return null;
        }

        var positions = graph.Input(InputRole.PrunedPositions);
        return new PrunedRowInputs((int)positions.Shape[-1].Fixed, rows, positions, graph.TryInput(InputRole.PrunedSequenceRows), graph.TryInput(InputRole.PrunedSequenceRuns),
            graph.TryInput(InputRole.PrunedAttentionLookahead));
    }

    /// <summary>
    /// The pruned rows of a pass (see <see cref="Set"/>): the rows, the output rows in their coordinates and the pruned runs table (tests).
    /// </summary>
    internal static (int[] Rows, int[] OutputRows, int[] Runs) Plan(ReadOnlySpan<int> runs, int runCount, ReadOnlySpan<int> outputRows, bool allRows, int bucket)
    {
        var plan = new PrunedRowInputs(1);
        int[] outputs = outputRows.ToArray();
        int p = plan.Fill(runs, runCount, outputs, [], allRows, bucket);
        return (plan._rowBuf[..p], outputs, plan._sequenceRunBuf[..(runCount * 4)]);
    }

    /// <summary>Rows the last pass computed in the pruned layers.</summary>
    public int LastRows { get; private set; }

    /// <summary>
    /// Sets the inputs, the <see cref="WellKnown.PrunedSymbol"/> and the <see cref="WellKnown.PrunedPastScalar"/> of one pass and rewrites
    /// <paramref name="outputRows"/> into the pruned rows' coordinates.
    /// </summary>
    /// <param name="model">The compiled model.</param>
    /// <param name="run">The pass's parameters.</param>
    /// <param name="runs">The pass's runs (slot, first row, row count, first position), 4 entries each; one run for a single sequence.</param>
    /// <param name="runCount">Runs in <paramref name="runs"/>.</param>
    /// <param name="outputRows">The rows of the pass whose outputs are read; rewritten to index the pruned rows.</param>
    /// <param name="positions">The pass's positions input ([T, A] row-major), or empty for a graph without positions.</param>
    /// <param name="allRows">Whether every row must be computed (the runtime reads the hidden states of all rows).</param>
    /// <param name="bucket">
    /// With a positive value the pruned row count is rounded up to a multiple of it (or to all rows), by starting the runs' suffixes earlier from
    /// the last run back: a step padded to a shape bucket keeps a bucketed shape in the pruned layers too.
    /// </param>
    /// <param name="lookahead">
    /// The pass's <see cref="InputRole.AttentionLookahead"/> entries, one per row, or empty when no row looks ahead; the graph's
    /// <see cref="InputRole.PrunedAttentionLookahead"/> (when it has one) gets those of the pruned rows (#1326).
    /// </param>
    public void Set(CompiledModel model, RunParameters run, ReadOnlySpan<int> runs, int runCount, Span<int> outputRows, ReadOnlySpan<int> positions, bool allRows,
        int bucket = 0, ReadOnlySpan<int> lookahead = default)
    {
        int p = Fill(runs, runCount, outputRows, positions, allRows, bucket);
        if (_lookahead is not null)
        {
            int entries = GatherLookahead(lookahead, p);
            model.SetInput<int>(_lookahead, _lookBuf.AsSpan(0, entries));
            run.Symbols[WellKnown.PrunedLookaheadSymbol] = entries;
        }

        LastRows = p;
        model.SetInput<int>(_rows!, _rowBuf.AsSpan(0, p));
        model.SetInput<int>(_positions!, _positionBuf.AsSpan(0, p * _positionAxes));
        if (_sequenceRows is not null)
        {
            model.SetInput<int>(_sequenceRows, _sequenceRowBuf.AsSpan(0, p * 4));
            model.SetInput<int>(_sequenceRuns!, _sequenceRunBuf.AsSpan(0, runCount * 4));
        }

        run.Symbols[WellKnown.PrunedSymbol] = p;
        run.Scalars[WellKnown.PrunedPastScalar] = runCount > 0 ? _sequenceRunBuf[3] : 0;
    }

    /// <summary>
    /// The lookahead entries of the <paramref name="p"/> pruned rows of the last <see cref="Fill"/> (tests: <see cref="PrunedLookahead"/>):
    /// one per pruned row when one of them looks ahead, else a single 0 (the plain kernels). Each run's pruned rows are its suffix, so an
    /// entry (clipped to its run by the runtimes) reaches pruned rows of its run only. Returns the entry count.
    /// </summary>
    private int GatherLookahead(ReadOnlySpan<int> lookahead, int p)
    {
        Grow(ref _lookBuf, Math.Max(p, 1));
        bool any = false;
        if (lookahead.Length > 1)
        {
            for (int i = 0; i < p; i++)
            {
                _lookBuf[i] = lookahead[_rowBuf[i]];
                any |= _lookBuf[i] != 0;
            }
        }

        if (!any)
        {
            _lookBuf[0] = 0;
            return 1;
        }

        return p;
    }

    /// <summary>The <see cref="InputRole.PrunedAttentionLookahead"/> entries of a pass (see <see cref="Set"/>; tests).</summary>
    internal static int[] PrunedLookahead(ReadOnlySpan<int> runs, int runCount, ReadOnlySpan<int> outputRows, ReadOnlySpan<int> lookahead, bool allRows, int bucket)
    {
        var plan = new PrunedRowInputs(1);
        int p = plan.Fill(runs, runCount, outputRows.ToArray(), [], allRows, bucket);
        int entries = plan.GatherLookahead(lookahead, p);
        return plan._lookBuf[..entries];
    }

    // Fills the buffers and rewrites the output rows; returns the pruned row count.
    private int Fill(ReadOnlySpan<int> runs, int runCount, Span<int> outputRows, ReadOnlySpan<int> positions, bool allRows, int bucket)
    {
        int rows = 0;
        for (int u = 0; u < runCount; u++)
        {
            rows = Math.Max(rows, runs[u * 4 + 1] + runs[u * 4 + 2]);
        }

        Grow(ref _rowBuf, rows);
        Grow(ref _positionBuf, rows * _positionAxes);
        Grow(ref _sequenceRowBuf, rows * 4);
        Grow(ref _sequenceRunBuf, runCount * 4);
        Grow(ref _start, runCount);
        Grow(ref _first, runCount);
        int total = 0, pruned = 0;
        for (int u = 0; u < runCount; u++)
        {
            int first = runs[u * 4 + 1], count = runs[u * 4 + 2];
            int from = first + count;
            if (allRows)
            {
                from = first;
            }
            else
            {
                foreach (int r in outputRows)
                {
                    if (r >= first && r < from)
                    {
                        from = r;
                    }
                }
            }

            _first[u] = from;
            total += count;
            pruned += first + count - from;
        }

        if (bucket > 0 && pruned < total)
        {
            int extra = Math.Min(total, (pruned + bucket - 1) / bucket * bucket) - pruned;
            for (int u = runCount - 1; u >= 0 && extra > 0; u--)
            {
                int grow = Math.Min(extra, _first[u] - runs[u * 4 + 1]);
                _first[u] -= grow;
                extra -= grow;
            }
        }

        int p = 0;
        for (int u = 0; u < runCount; u++)
        {
            int slot = runs[u * 4], first = runs[u * 4 + 1], count = runs[u * 4 + 2], position = runs[u * 4 + 3];
            int from = _first[u];
            int kept = first + count - from;
            _start[u] = p;
            _sequenceRunBuf[u * 4] = slot;
            _sequenceRunBuf[u * 4 + 1] = p;
            _sequenceRunBuf[u * 4 + 2] = kept;
            _sequenceRunBuf[u * 4 + 3] = position + from - first;
            for (int row = from; row < first + count; row++, p++)
            {
                _rowBuf[p] = row;
                _sequenceRowBuf[p * 4] = slot;
                _sequenceRowBuf[p * 4 + 1] = position + row - first;
                _sequenceRowBuf[p * 4 + 2] = kept;
                _sequenceRowBuf[p * 4 + 3] = u;
                if (positions.Length > 0)
                {
                    positions.Slice(row * _positionAxes, _positionAxes).CopyTo(_positionBuf.AsSpan(p * _positionAxes));
                }
                else
                {
                    _positionBuf.AsSpan(p * _positionAxes, _positionAxes).Fill(position + row - first);
                }
            }
        }

        for (int i = 0; i < outputRows.Length; i++)
        {
            int r = outputRows[i];
            int u = 0;
            while (u < runCount - 1 && (r < runs[u * 4 + 1] || r >= runs[u * 4 + 1] + runs[u * 4 + 2]))
            {
                u++;
            }

            outputRows[i] = _start[u] + r - _first[u];
        }

        return p;
    }

    private static void Grow(ref int[] buffer, int length)
    {
        if (buffer.Length < length)
        {
            buffer = new int[Math.Max(length, buffer.Length * 2)];
        }
    }
}
