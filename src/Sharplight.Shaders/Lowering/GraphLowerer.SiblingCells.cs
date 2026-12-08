using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Sibling output cells (#2460, <see cref="LoweringOptions.SiblingCellBytes"/>): on WebGPU, wgpu tracks the state of whole buffers and
/// orders two dispatches of a compute pass whenever one binds a buffer read-write that the other binds at all, so launches of one
/// barrier batch that write the shared activation arena are all ordered. The outputs of the units of a dependency level that holds
/// several (the Q / K / V projections, rope of Q beside the K / V cache writes) therefore go to cells, buffers of their own, so that the
/// level's launches only read the arena. A dispatch after the first of a batch skips wgpu's barrier only when every buffer it binds
/// read-write is new to the compute pass, so a value placed once the level has emitted a launch (a later launch of the batch writes it)
/// takes a cell whose last value died <see cref="SiblingCellFreshLevels"/> levels back (a pass holds 64 dispatches); the values of the
/// level's first launch and of the members of a multi-output matvec group (the fused Q / K / V matvec that serves the decode rows) take
/// any free cell: that launch's barrier covers them.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Levels between the death of a cell's value and a later sibling unit writing the cell (about 64 dispatches).</summary>
    internal const int SiblingCellFreshLevels = 64;

    private readonly List<SiblingCell> _cells = [];
    private readonly Dictionary<Value, SiblingCell> _cellOf = [];
    private long _cellBytes;

    /// <summary>Per unit (lowering order): its place among the units of its level that launch kernels, or -1 when it is the only one.</summary>
    private int[] _siblingOrdinal = [];

    /// <summary>The number of launches emitted before the level being lowered, and the unit being lowered.</summary>
    private int _levelLaunchStart;
    private LoweringUnit? _currentUnit;

    /// <summary>Numbers the units of each dependency level that holds more than one (views launch nothing and do not count).</summary>
    private void IndexSiblings(List<LoweringUnit> units)
    {
        _siblingOrdinal = new int[units.Count];
        if (_opt.SiblingCellBytes <= 0)
        {
            Array.Fill(_siblingOrdinal, -1);
            return;
        }

        var byLevel = new Dictionary<int, List<int>>();
        for (int i = 0; i < units.Count; i++)
        {
            _siblingOrdinal[i] = -1;
            if (!units[i].IsView)
            {
                if (!byLevel.TryGetValue(units[i].Level, out var list))
                {
                    byLevel[units[i].Level] = list = [];
                }

                list.Add(i);
            }
        }

        foreach (var list in byLevel.Values)
        {
            if (list.Count > 1)
            {
                for (int k = 0; k < list.Count; k++)
                {
                    _siblingOrdinal[list[k]] = k;
                }
            }
        }
    }

    /// <summary>
    /// The cell for a value of <paramref name="bytes"/> produced by the unit being lowered, or null when it goes to the arena (no siblings at
    /// its level, larger than the budget allows, or no cell that is free and fresh enough within it).
    /// </summary>
    private BufferDecl? TakeCell(Value v, long bytes)
    {
        if (_unitIndex < 0 || _unitIndex >= _siblingOrdinal.Length || _siblingOrdinal[_unitIndex] < 0)
        {
            return null;
        }

        bytes = (Math.Max(bytes, 16) + 255) & ~255L;
        int level = _unitLevels[_unitIndex];
        // A member of a multi-output matvec group is written by the group's one launch at the decode rows, with the first member.
        bool first = _launches.Count == _levelLaunchStart || (_currentUnit?.Node is { } node && TryGetMatvecGroup(node, out _));
        int freshLevels = first ? 1 : SiblingCellFreshLevels;
        SiblingCell? best = null;
        foreach (var cell in _cells)
        {
            if (cell.Live || level - cell.FreedLevel < freshLevels)
            {
                continue;
            }

            // The smallest cell that holds the value, else the largest one (grown).
            bool fits = cell.Buffer.Bytes >= bytes;
            if (best is null || (fits && (best.Buffer.Bytes < bytes || cell.Buffer.Bytes < best.Buffer.Bytes))
                || (!fits && best.Buffer.Bytes < bytes && cell.Buffer.Bytes > best.Buffer.Bytes))
            {
                best = cell;
            }
        }

        long added = best is null ? bytes : Math.Max(0, bytes - best.Buffer.Bytes);
        if (_cellBytes + added > _opt.SiblingCellBytes)
        {
            return null;
        }

        _cellBytes += added;
        if (best is null)
        {
            best = new SiblingCell { Buffer = NewBuffer(BufferKind.Activations, "cell:" + _cells.Count.ToString(System.Globalization.CultureInfo.InvariantCulture), bytes) };
            _cells.Add(best);
        }

        best.Buffer.Bytes = Math.Max(best.Buffer.Bytes, bytes);
        best.Live = true;
        _cellOf[v] = best;
        return best.Buffer;
    }

    /// <summary>Frees the cell of <paramref name="root"/>, if it has one, at dependency level <paramref name="level"/>.</summary>
    private void FreeCell(Value root, int level)
    {
        if (_cellOf.Remove(root, out var cell))
        {
            cell.Live = false;
            cell.FreedLevel = level;
        }
    }
}
