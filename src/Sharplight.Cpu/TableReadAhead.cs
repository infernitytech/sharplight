using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Read-ahead of the rows that a segment's gathers take from one large table in a memory-mapped file: the first gather queues the reads of all
/// their rows (<see cref="MappedMemory.WillNeed"/>), so they overlap, and the faults find exactly those pages. Without it every row
/// faults on its own and reads the file system's read-ahead window around itself (Qwen3.8-Flash-Next's 27 GiB n-gram table: 25 GB read for
/// the 2.5 MB of a 1,723-token prompt's rows; docs/benchmarks.md section 266).
/// </summary>
/// <remarks>Only hints: the rows are gathered as before. <c>SHARPLIGHT_TABLE_READ_AHEAD=0</c> turns it off.</remarks>
internal sealed unsafe class TableReadAhead
{
    /// <summary>Tables of this size on take part; smaller ones are soon resident.</summary>
    public const long MinTableBytes = 64L << 20;

    /// <summary>Rows per work item.</summary>
    private const long RowsPerChunk = 64;

    private readonly TRef _table;
    private readonly long _rows;
    private readonly long _rowBytes;
    private readonly List<TRef> _indices = [];
    private readonly Action<int> _body;
    private CpuOp? _first;
    private long _n;

    /// <param name="table">The table [rows, ...].</param>
    /// <param name="rowBytes">Bytes of a row.</param>
    public TableReadAhead(TRef table, long rowBytes)
    {
        _table = table;
        _rows = table.Dims[0];
        _rowBytes = rowBytes;
        _body = Body;
    }

    /// <summary>Whether the toggle allows it and the platform has the hint.</summary>
    public static bool Enabled => MappedMemory.IsSupported && FeatureToggles.Read("SHARPLIGHT_TABLE_READ_AHEAD") is not ("0" or "off" or "false");

    /// <summary>
    /// Adds a gather's indices. False when they lie in another buffer than the first gather's, so they may not be computed yet when that
    /// one runs, or have another row count (they then start a read-ahead of their own).
    /// </summary>
    public bool TryAdd(TRef indices)
    {
        if (_indices.Count > 0 && (_indices[0].Buf != indices.Buf || _indices[0].Sym != indices.Sym || _indices[0].Dims[0] != indices.Dims[0]))
        {
            return false;
        }

        _indices.Add(indices);
        return true;
    }

    /// <summary>Queues the rows of every gather when <paramref name="op"/> is the first of them to run.</summary>
    public void Run(CpuOp op, RunParameters p)
    {
        if ((_first ??= op) != op)
        {
            return;
        }

        _n = _indices[0].Dim(0, p);
        long perIndex = (_n + RowsPerChunk - 1) / RowsPerChunk;
        CpuParallel.For(checked((int)(perIndex * _indices.Count)), _body);
    }

    private void Body(int c)
    {
        var indices = _indices[c % _indices.Count];
        long start = c / _indices.Count * RowsPerChunk;
        long end = Math.Min(_n, start + RowsPerChunk);
        for (long i = start; i < end; i++)
        {
            long id = ((int*)indices.P)[i * indices.Strides[0]];
            if ((ulong)id < (ulong)_rows)
            {
                MappedMemory.WillNeed(_table.P + id * _rowBytes, _rowBytes);
            }
        }
    }
}
