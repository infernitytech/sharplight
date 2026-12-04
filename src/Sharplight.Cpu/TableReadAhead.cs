using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Read-ahead of the rows that a segment's gathers take from one large table in a memory-mapped file: the first gather queues the reads of all
/// their rows (<see cref="MappedMemory.WillNeed"/>), so they overlap, and the faults find exactly those pages. Without it every row
/// faults on its own and reads the file system's read-ahead window around itself (Qwen3.8-Flash-Next's 27 GiB n-gram table: 25 GB read for
/// the 2.5 MB of a 1,723-token prompt's rows; docs/benchmarks.md section 266).
/// </summary>
/// <remarks>
/// Only hints: the rows are gathered as before. <c>SHARPLIGHT_TABLE_READ_AHEAD=0</c> turns it off.
/// <para>
/// After queueing every row, a second pass maps them (<see cref="MappedMemory.Populate"/>, waiting for the reads that the first pass started). A
/// queued page that nothing has mapped yet sits on the inactive file list, the first thing a memory-limited cgroup reclaims; when the expert cache
/// filled at the same time, some of the rows went before the gathers took them and each faulted again with the file system's read-around (+8.4k
/// major faults, a 2x prompt; #912, docs/benchmarks.md section 317.5). Mapped pages must be unmapped first and get a second chance from their
/// accessed bit. <c>SHARPLIGHT_TABLE_POPULATE=0</c> skips that pass.
/// </para>
/// </remarks>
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
    private readonly Action<int> _populate;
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
        _populate = PopulateBody;
    }

    /// <summary>Whether the toggle allows it and the platform has the hint.</summary>
    public static bool Enabled => MappedMemory.IsSupported && FeatureToggles.ReadBool("SHARPLIGHT_TABLE_READ_AHEAD") is not false;

    /// <summary>Whether the rows are mapped after they were queued (<c>SHARPLIGHT_TABLE_POPULATE</c>, default on).</summary>
    private static readonly bool s_populate = FeatureToggles.ReadBool("SHARPLIGHT_TABLE_POPULATE") is not false;

    /// <summary>
    /// <c>SHARPLIGHT_TABLE_READ_AHEAD_TRACE=1</c> (diagnostics, #912): each gather checks every row's pages with <c>mincore</c> before it reads
    /// them and writes to stderr how many were no longer in the page cache, plus the times of the read-ahead's passes.
    /// </summary>
    public static bool Trace { get; } = FeatureToggles.ReadBool("SHARPLIGHT_TABLE_READ_AHEAD_TRACE") is true;

    private long _missing;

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
        int chunks = checked((int)(perIndex * _indices.Count));
        long start = Trace ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        CpuParallel.For(chunks, _body);
        long queued = Trace ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        if (s_populate)
        {
            CpuParallel.For(chunks, _populate);
        }

        if (Trace)
        {
            Console.Error.WriteLine(FormattableString.Invariant(
                $"table read-ahead: {_n * _indices.Count} rows, queued in {System.Diagnostics.Stopwatch.GetElapsedTime(start, queued).TotalMilliseconds:F1} ms, mapped in {System.Diagnostics.Stopwatch.GetElapsedTime(queued).TotalMilliseconds:F1} ms"));
        }
    }

    /// <summary>Counts <paramref name="row"/> when part of it is not in the page cache (<see cref="Trace"/>).</summary>
    public void CheckResident(byte* row)
    {
        if (MappedFileReads.ResidentBytes(row, _rowBytes, Environment.SystemPageSize) < _rowBytes)
        {
            Interlocked.Increment(ref _missing);
        }
    }

    /// <summary>Writes the rows that <see cref="CheckResident"/> found missing since the last report (<see cref="Trace"/>).</summary>
    public void Report(long rows)
    {
        long missing = Interlocked.Exchange(ref _missing, 0);
        Console.Error.WriteLine(FormattableString.Invariant($"table gather: {missing} of {rows} rows not in the page cache"));
    }

    private void Body(int c) => Advise(c, populate: false);

    private void PopulateBody(int c) => Advise(c, populate: true);

    private void Advise(int c, bool populate)
    {
        var indices = _indices[c % _indices.Count];
        long start = c / _indices.Count * RowsPerChunk;
        long end = Math.Min(_n, start + RowsPerChunk);
        for (long i = start; i < end; i++)
        {
            long id = ((int*)indices.P)[i * indices.Strides[0]];
            if ((ulong)id < (ulong)_rows)
            {
                if (populate)
                {
                    MappedMemory.Populate(_table.P + id * _rowBytes, _rowBytes);
                }
                else
                {
                    MappedMemory.WillNeed(_table.P + id * _rowBytes, _rowBytes);
                }
            }
        }
    }
}
