using System.Diagnostics;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Metal;

/// <summary>
/// A <see cref="MappedFilePrefault"/> of one mapping started when the placement is known (#936,
/// <see cref="MetalDevice.StartMappedWeightPrefetch"/>), on a background task, so the reads overlap graph lowering and kernel loads. The first
/// <see cref="MetalDevice.TryWrapMapping"/> of the mapping waits for it and then runs the prefault once more, which only touches the pieces
/// still cached (<c>mincore</c>) and reads those that were not reached or were evicted again.
/// </summary>
/// <remarks>
/// Locking (#1052): which ranges Metal wraps is only known after lowering, so the early prefault locks every weight of the device's segments
/// in the mapping (<see cref="LockRanges"/>) as it reads them, and the wrap takes the locks over (<see cref="TakeLocks"/>): the segment
/// unlocks them once its residency set is committed, as it does its own. Locking afterwards in the wrap's prefault cost 150-190 ms for the
/// 4.9 GB Llama-3.1-8B package on the Mac mini, most of what the early start gained. The sources of weights that end up copied (repacked)
/// are unlocked before the segment commits its residency set (#1307, <see cref="UnlockInside"/>): held while the copies were wired, they
/// wired a Q8_0 model twice.
/// </remarks>
internal sealed unsafe class MappedFileEarlyPrefault
{
    /// <summary>
    /// The pieces run on the thread pool, as many at a time as reads may be in flight: on the load threads (<see cref="LoadThreads.Scheduler"/>,
    /// one per core) they would take the slots lowering and kernel loads run on, and threads waiting for a read slot spin.
    /// </summary>
    private static readonly ParallelOptions Parallelism = new() { MaxDegreeOfParallelism = MappedFileReads.Readers };

    private readonly CancellationTokenSource _cancel;
    private readonly Task<bool> _task;
    private readonly long _startTicks = Stopwatch.GetTimestamp();
    private long _endTicks;
    private int _stopped;
    private readonly List<(nint Start, long Bytes)> _locked = [];

    /// <summary>Starts reading [<paramref name="mappingBase"/>, + <paramref name="mappingLength"/>) through <paramref name="path"/>.</summary>
    /// <param name="mappingBase">The mapping's first byte.</param>
    /// <param name="mappingLength">The mapping's size.</param>
    /// <param name="path">The mapped file, or null (pages are only touched).</param>
    /// <param name="mappingFileOffset">Offset of <paramref name="mappingBase"/> in <paramref name="path"/>.</param>
    /// <param name="lockRanges">The ranges of the mapping to lock as they are read (sorted by start), or null.</param>
    /// <param name="cancellationToken">The compilation's token.</param>
    public MappedFileEarlyPrefault(nint mappingBase, long mappingLength, string? path, long mappingFileOffset,
        IReadOnlyList<(nint Start, long Bytes)>? lockRanges, CancellationToken cancellationToken)
    {
        MappingBase = mappingBase;
        MappingLength = mappingLength;
        _cancel = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var token = _cancel.Token;
        _task = Task.Run(() =>
        {
            try
            {
                return MappedFilePrefault.Run((byte*)mappingBase, mappingLength, path, mappingFileOffset, Environment.SystemPageSize,
                    lockRanges, _locked, token, Parallelism);
            }
            finally
            {
                Volatile.Write(ref _endTicks, Stopwatch.GetTimestamp());
            }
        }, CancellationToken.None);
    }

    /// <summary>The mapping's first byte.</summary>
    public nint MappingBase { get; }

    /// <summary>The mapping's size.</summary>
    public long MappingLength { get; }

    /// <summary>
    /// Merges the weights of a mapping into the ranges to lock: sorted, joined across gaps of at most <see cref="MappedWeightRuns.MaxGapBytes"/>
    /// (as the wrapped runs are).
    /// </summary>
    /// <param name="weights">The weights' first bytes and sizes.</param>
    public static List<(nint Start, long Bytes)> LockRanges(IEnumerable<(nint Start, long Bytes)> weights)
    {
        var ranges = new List<(nint Start, long Bytes)>();
        foreach (var (start, bytes) in weights.OrderBy(w => w.Start))
        {
            if (ranges.Count > 0 && ranges[^1] is var last && start - (last.Start + (nint)last.Bytes) <= MappedWeightRuns.MaxGapBytes)
            {
                ranges[^1] = (last.Start, Math.Max(last.Bytes, start + (nint)bytes - last.Start));
            }
            else
            {
                ranges.Add((start, bytes));
            }
        }

        return ranges;
    }

    /// <summary>
    /// Moves the ranges this prefault locked to <paramref name="locked"/> (the wrapping segment's, which it unlocks after committing its
    /// residency set); with null, unlocks them. Returns whether there were any. Call after <see cref="Wait"/>.
    /// </summary>
    /// <param name="locked">The list that takes the locks over, or null.</param>
    public bool TakeLocks(List<(nint Start, long Bytes)>? locked)
    {
        lock (_locked)
        {
            if (_locked.Count == 0)
            {
                return false;
            }

            if (locked is null)
            {
                MappedFilePrefault.Unlock(_locked);
                return true;
            }

            lock (locked)
            {
                locked.AddRange(_locked);
            }

            _locked.Clear();
            return true;
        }
    }

    /// <summary>
    /// Waits for the reads and unlocks the pages of <paramref name="ranges"/> this prefault locked (#1307, the sources of copied weights,
    /// <see cref="MappedFilePrefault.UnlockInside"/>); returns the bytes unlocked.
    /// </summary>
    /// <param name="ranges">The ranges to unlock.</param>
    public long UnlockInside(IReadOnlyCollection<(nint Start, long Bytes)> ranges)
    {
        _ = Wait();
        return MappedFilePrefault.UnlockInside(_locked, ranges, Environment.SystemPageSize);
    }

    /// <summary>
    /// Waits until the reads are done (or stopped); returns the milliseconds waited and a timing description. A failed read is left to the
    /// prefault that follows.
    /// </summary>
    public (double WaitedMs, string Description) Wait()
    {
        long waitStart = Stopwatch.GetTimestamp();
        bool read = false;
        string outcome;
        try
        {
            read = _task.GetAwaiter().GetResult();
            outcome = _cancel.IsCancellationRequested ? "stopped" : read ? "file reads" : "page touches";
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            outcome = "failed: " + e.Message;
        }

        double waited = Stopwatch.GetElapsedTime(waitStart).TotalMilliseconds;
        double ran = Stopwatch.GetElapsedTime(_startTicks, Volatile.Read(ref _endTicks)).TotalMilliseconds;
        double before = Stopwatch.GetElapsedTime(_startTicks, waitStart).TotalMilliseconds;
        return (waited, $"early prefault {ran:F0} ms ({outcome}, {MappingLength / 1e3 / Math.Max(ran, 1e-3):F0} MB/s), started {before:F0} ms before the wrap, waited {waited:F0} ms");
    }

    /// <summary>Stops the reads and waits for the pieces in flight (once; later calls return at once).</summary>
    public void Stop()
    {
        if (Interlocked.Exchange(ref _stopped, 1) != 0)
        {
            return;
        }

        _cancel.Cancel();
        _ = Wait();
        _ = TakeLocks(null);
        _cancel.Dispose();
    }
}
