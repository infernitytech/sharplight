using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;

namespace Sharplight.Cpu;

/// <summary>
/// One parallel loop of <see cref="CpuThreadPool"/>. The items are split into one contiguous range per participant
/// (the caller is participant 0, worker <c>i</c> is participant <c>i + 1</c>); each participant first works through its own
/// range, then steals from the others' ranges. Consecutive ops that split their outputs alike thus run the same region on
/// the same core, which finds the previous op's output for that region in its own caches, while a participant that is
/// descheduled (a shared machine) still has its remaining items taken by the others. Items are claimed several at a
/// time when there are many per participant; each range's counter has its own cache line. A participant adds the items it ran
/// to the completion count once per range it worked in, not per claim.
/// <para>
/// A job split by last-level cache (<c>caches</c> &gt; 1) instead has one contiguous range per cache (CCD): every participant
/// starts in the range of the cache of the CPU it runs on (<see cref="CpuTopology.CurrentLastLevelCache"/>) and the
/// participants of one cache claim that range's items in order, so tasks that run at the same time on one CCD share
/// operands (Winograd's weight blocks) that each CCD then reads once into its own L3; the ranges are stolen as usual.
/// </para>
/// </summary>
internal sealed class CpuThreadJob
{
    /// <summary>Claims per participant aimed for; fewer items per claim keep coarse loops balanced.</summary>
    private const int ClaimsPerParticipant = 8;

    /// <summary>Longs between two counters (128 bytes: adjacent-line prefetch pairs).</summary>
    private const int CounterStride = 16;

    /// <summary>The loop body, called once per item.</summary>
    private Action<int>? _body;
    private int _count;
    private int _ranges;
    private int _batch;
    private long[] _counters = []; // [(r + 1) * stride]: next item of range r; [(ranges + 1) * stride]: done items
    private bool _byCache;
    private ExceptionDispatchInfo? _error;
    private int _users; // workers inside Enter .. Leave (#1525)

    /// <summary>An idle job; <see cref="Reset"/> gives it a loop before it is published.</summary>
    public CpuThreadJob()
    {
    }

    /// <summary>
    /// A job of <paramref name="count"/> items for the caller and <paramref name="participants"/> workers, split into one range
    /// per participant, or into one range per last-level cache when <paramref name="caches"/> &gt; 1.
    /// </summary>
    public CpuThreadJob(Action<int> body, int count, int participants, int caches = 1) => Reset(body, count, participants, caches);

    /// <summary>
    /// Gives this job a new loop (the arguments of <see cref="CpuThreadJob(Action{int}, int, int, int)"/>), reusing its counters (#1525: one
    /// job object per parallel loop allocated ~1.3 KB per loop, 7 MB per packed-sequence encoder call). Only while no worker can see the
    /// job: it is not published and <see cref="Users"/> is 0 (<see cref="CpuThreadPool"/>).
    /// </summary>
    public void Reset(Action<int> body, int count, int participants, int caches = 1)
    {
        _body = body;
        _count = count;
        Participants = participants;
        _byCache = caches > 1 && participants > 0;
        _ranges = Math.Max(1, Math.Min(count, _byCache ? caches : participants + 1));
        _batch = Math.Max(1, count / ((participants + 1) * ClaimsPerParticipant));
        _error = null;
        int length = (_ranges + 2) * CounterStride;
        if (_counters.Length < length)
        {
            _counters = new long[length];
        }

        for (int r = 0; r < _ranges; r++)
        {
            _counters[(r + 1) * CounterStride] = RangeStart(r);
        }

        _counters[(_ranges + 1) * CounterStride] = 0;
    }

    /// <summary>Drops the finished loop's body so the idle job keeps no closure alive.</summary>
    public void Clear() => _body = null;

    /// <summary>Workers with an id below this value help with the job.</summary>
    public int Participants { get; private set; }

    /// <summary>Workers that entered the job (<see cref="TryEnter"/>) and have not left it.</summary>
    public int Users => Volatile.Read(ref _users);

    /// <summary>
    /// Registers a worker that read this job from <paramref name="current"/>; false (and nothing registered) when the job is no longer the
    /// published one there, i.e. the worker is late and the job may be reset. The increment comes first, so a job whose <see cref="Users"/>
    /// read 0 before it was reset is either still unpublished here (the worker backs off) or published again with its new loop.
    /// </summary>
    public bool TryEnter(ref CpuThreadJob? current)
    {
        Interlocked.Increment(ref _users);
        if (ReferenceEquals(Volatile.Read(ref current), this))
        {
            return true;
        }

        Interlocked.Decrement(ref _users);
        return false;
    }

    /// <summary>Unregisters a worker of <see cref="TryEnter"/>.</summary>
    public void Leave() => Interlocked.Decrement(ref _users);

    /// <summary>All items have finished.</summary>
    public bool IsComplete => Volatile.Read(ref _counters[(_ranges + 1) * CounterStride]) >= _count;

    /// <summary>The first exception thrown by an item, if any.</summary>
    public ExceptionDispatchInfo? Error => Volatile.Read(ref _error);

    /// <summary>Runs items of participant <paramref name="participant"/>'s own range, then of the other ranges, until none are left.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Work(int participant)
    {
        int own = (_byCache ? CpuTopology.CurrentLastLevelCache() : participant) % _ranges;
        ref long done = ref _counters[(_ranges + 1) * CounterStride];
        for (int k = 0; k < _ranges; k++)
        {
            int r = (own + k) % _ranges;
            long end = RangeStart(r + 1);
            ref long next = ref _counters[(r + 1) * CounterStride];
            long start, ran = 0;
            while (Volatile.Read(ref next) < end && (start = Interlocked.Add(ref next, _batch) - _batch) < end)
            {
                long stop = Math.Min(end, start + _batch);
                for (long i = start; i < stop; i++)
                {
                    try
                    {
                        _body!((int)i);
                    }
                    catch (Exception e)
                    {
                        Interlocked.CompareExchange(ref _error, ExceptionDispatchInfo.Capture(e), null);
                    }
                }

                ran += stop - start;
            }

            // Counted once per range: one add per claim on this line, shared by every participant on every CCD, cost
            // 1024-item loops ~12 us at 56-112 threads on the EPYC 7663 (#615, benchmarks §285).
            if (ran > 0)
            {
                Interlocked.Add(ref done, ran);
            }
        }
    }

    /// <summary>First item of range <paramref name="r"/> (ranges differ in size by at most one item).</summary>
    private long RangeStart(int r) => (long)_count * r / _ranges;
}
