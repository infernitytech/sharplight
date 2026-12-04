using System.Diagnostics;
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
/// Before each gather, the rows of that gather that are no longer in the page cache are queued again (<c>mincore</c>, then
/// <see cref="MappedMemory.WillNeed"/>). A queued page that nothing has mapped yet sits on the inactive file list, the first thing a
/// memory-limited cgroup reclaims: when the expert cache filled at the same time, about a quarter of a prompt pass's rows went before the
/// gathers took them, and each faulted again on its own with btrfs's 4 MiB read-around (+8.5k major faults, a 2x prompt; #912,
/// docs/benchmarks.md section 317.5). Queued again they are read exactly and together. <c>SHARPLIGHT_TABLE_REQUEUE=0</c> skips that check.
/// </para>
/// </remarks>
internal sealed unsafe class TableReadAhead
{
    /// <summary>Tables of this size on take part; smaller ones are soon resident.</summary>
    public const long MinTableBytes = 64L << 20;

    /// <summary>Rows per work item.</summary>
    private const long RowsPerChunk = 64;

    /// <summary>Whether each gather queues its rows again that left the page cache (<c>SHARPLIGHT_TABLE_REQUEUE</c>, default on).</summary>
    private static readonly bool s_requeue = FeatureToggles.ReadBool("SHARPLIGHT_TABLE_REQUEUE") is not false;

    /// <summary>
    /// Checks per gather at most (<c>SHARPLIGHT_TABLE_REQUEUE_ROUNDS</c>, default 3): under a cgroup limit some queued pages are not read at all (the
    /// read-ahead gives up on pages it cannot allocate at once), and a second check catches most of them.
    /// </summary>
    private static readonly int s_requeueRounds = Math.Max(1, FeatureToggles.ReadInt("SHARPLIGHT_TABLE_REQUEUE_ROUNDS") ?? 3);

    private readonly TRef _table;
    private readonly long _rows;
    private readonly long _rowBytes;
    private readonly long _page = Environment.SystemPageSize;
    private readonly List<TRef> _indices = [];
    private readonly Action<int> _queueAll;
    private readonly Action<int> _requeue;
    private CpuOp? _first;
    private long _n;
    private TRef? _current;
    private long _requeued;
    private long _missing;

    /// <param name="table">The table [rows, ...].</param>
    /// <param name="rowBytes">Bytes of a row.</param>
    public TableReadAhead(TRef table, long rowBytes)
    {
        _table = table;
        _rows = table.Dims[0];
        _rowBytes = rowBytes;
        _queueAll = QueueAll;
        _requeue = Requeue;
    }

    /// <summary>Whether the toggle allows it and the platform has the hint.</summary>
    public static bool Enabled => MappedMemory.IsSupported && FeatureToggles.ReadBool("SHARPLIGHT_TABLE_READ_AHEAD") is not false;

    /// <summary>
    /// <c>SHARPLIGHT_TABLE_READ_AHEAD_TRACE=1</c> (diagnostics, #912): writes to stderr when the rows were queued and how many each gather queued
    /// again, and has each gather check every row with <c>mincore</c> right before it reads it, counting those not in the page cache.
    /// </summary>
    public static bool Trace { get; } = FeatureToggles.ReadBool("SHARPLIGHT_TABLE_READ_AHEAD_TRACE") is true;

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

    /// <summary>
    /// Before the gather <paramref name="op"/> of <paramref name="indices"/>: queues the rows of every gather when it is the first of them, then
    /// queues its own rows again that are not in the page cache.
    /// </summary>
    public void Run(CpuOp op, TRef indices, RunParameters p)
    {
        long start = Trace ? Stopwatch.GetTimestamp() : 0;
        if ((_first ??= op) == op)
        {
            _n = _indices[0].Dim(0, p);
            long perIndex = (_n + RowsPerChunk - 1) / RowsPerChunk;
            CpuParallel.For(checked((int)(perIndex * _indices.Count)), _queueAll);
            if (Trace)
            {
                Console.Error.WriteLine(FormattableString.Invariant(
                    $"table read-ahead at {(double)start / Stopwatch.Frequency:F3} s (monotonic): {_n * _indices.Count} rows queued in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F1} ms"));
            }
        }

        if (!s_requeue)
        {
            return;
        }

        start = Trace ? Stopwatch.GetTimestamp() : 0;
        _current = indices;
        long total = 0;
        int rounds = 0;
        while (rounds < s_requeueRounds)
        {
            rounds++;
            CpuParallel.For(checked((int)((_n + RowsPerChunk - 1) / RowsPerChunk)), _requeue);
            long requeued = Interlocked.Exchange(ref _requeued, 0);
            total += requeued;
            if (requeued == 0)
            {
                break;
            }
        }

        _current = null;
        if (Trace)
        {
            Console.Error.WriteLine(FormattableString.Invariant(
                $"table gather: {total} of {_n} rows queued again in {rounds} round(s) ({Stopwatch.GetElapsedTime(start).TotalMilliseconds:F1} ms)"));
        }
    }

    /// <summary>Counts <paramref name="row"/> when part of it is not in the page cache (<see cref="Trace"/>).</summary>
    public void CheckResident(byte* row)
    {
        if (MappedFileReads.ResidentBytes(row, _rowBytes, _page) < _rowBytes)
        {
            Interlocked.Increment(ref _missing);
        }
    }

    /// <summary>Writes the rows that <see cref="CheckResident"/> found missing since the last report (<see cref="Trace"/>).</summary>
    public void Report(long rows)
        => Console.Error.WriteLine(FormattableString.Invariant($"table gather: {Interlocked.Exchange(ref _missing, 0)} of {rows} rows not in the page cache when read"));

    private void QueueAll(int c)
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

    private void Requeue(int c)
    {
        var indices = _current!;
        long start = c * RowsPerChunk;
        long end = Math.Min(_n, start + RowsPerChunk);
        long requeued = 0;
        for (long i = start; i < end; i++)
        {
            long id = ((int*)indices.P)[i * indices.Strides[0]];
            if ((ulong)id < (ulong)_rows && MappedFileReads.ResidentBytes(_table.P + id * _rowBytes, _rowBytes, _page) < _rowBytes)
            {
                MappedMemory.WillNeed(_table.P + id * _rowBytes, _rowBytes);
                requeued++;
            }
        }

        if (requeued > 0)
        {
            Interlocked.Add(ref _requeued, requeued);
        }
    }
}
