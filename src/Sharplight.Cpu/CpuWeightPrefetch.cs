using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// Cross-step weight prefetch (#306, opt-in through <see cref="DiagnosticSwitches.WeightPrefetchKiB"/>): the packed weights of a
/// segment's weight-heavy steps (<see cref="CpuOp.StreamedWeights"/>) laid end to end in step order. Before step <c>i</c> runs,
/// <see cref="Enter"/> moves the window to the weights of the steps after <c>i</c>, bounded by a budget of bytes ahead of them;
/// every claim of a parallel loop on the thread pool (<see cref="CpuThreadJob"/>) then issues L2 prefetches (<c>prefetcht1</c>) for
/// the next slice of that window. The lines spill from the prefetching cores' L2 into their L3, so a step whose weights stream from
/// DRAM (batch-1 conv nets: ~100 MB of weights do not stay in the L3 between runs) could find them there, fetched while DRAM idled
/// during the compute-bound steps before it. On a Zen 3 EPYC the window ran fully ahead but the late convs were not faster
/// (docs/benchmarks.md §175), so it is off by default. Only used when the weights exceed the budget and on x86.
/// </summary>
internal sealed unsafe class CpuWeightPrefetch
{
    /// <summary>Smallest weights of a step that take part (smaller ones are compute-bound and stay in L2).</summary>
    internal const long MinStepBytes = 256 * 1024;

    private readonly nint[] _regions;
    private readonly long[] _starts;      // [regions + 1]: offset of each region in the concatenation
    private readonly long[] _stepStarts;  // [steps]: offset of the first region after step i
    private readonly long _budget;
    private readonly int _slice;
    private long _cursor;
    private long _limit;

    private CpuWeightPrefetch(nint[] regions, long[] starts, long[] stepStarts, long budget, int slice)
    {
        _regions = regions;
        _starts = starts;
        _stepStarts = stepStarts;
        _budget = budget;
        _slice = slice;
    }

    /// <summary>The thread's active prefetch (set by the segment while it runs its steps; passed on by <see cref="CpuParallel.For"/>).</summary>
    [ThreadStatic]
    internal static CpuWeightPrefetch? Current;

    /// <summary>Total bytes of the participating weights.</summary>
    public long Bytes => _starts[^1];

    /// <summary>Offset of the next slice to prefetch (tests).</summary>
    internal long Cursor => Volatile.Read(ref _cursor);

    /// <summary>End of the current window (tests).</summary>
    internal long Limit => Volatile.Read(ref _limit);

    /// <summary>
    /// The prefetch for <paramref name="ops"/> under <see cref="DiagnosticSwitches.WeightPrefetchKiB"/>, or null when it is off,
    /// not on x86, or the weight-heavy steps together fit within the budget.
    /// </summary>
    public static CpuWeightPrefetch? Create(IReadOnlyList<CpuOp> ops)
    {
        long kib = DiagnosticSwitches.WeightPrefetchKiB;
        if (kib <= 0 || !Sse.IsSupported)
        {
            return null;
        }

        return Create(ops, kib == 1 ? CpuTopology.LastLevelCacheBytes / 2 : kib * 1024, DiagnosticSwitches.WeightPrefetchSlice);
    }

    /// <summary>The prefetch for <paramref name="ops"/> with a window of <paramref name="budget"/> bytes, or null when the weights fit within it.</summary>
    internal static CpuWeightPrefetch? Create(IReadOnlyList<CpuOp> ops, long budget, int slice)
    {
        var regions = new List<nint>();
        var starts = new List<long> { 0 };
        var stepStarts = new long[ops.Count];
        long total = 0;
        for (int i = 0; i < ops.Count; i++)
        {
            var (p, bytes) = ops[i].StreamedWeights;
            if (p != 0 && bytes >= MinStepBytes)
            {
                regions.Add(p);
                total += bytes;
                starts.Add(total);
            }

            stepStarts[i] = total;
        }

        return total <= budget ? null : new CpuWeightPrefetch([.. regions], [.. starts], stepStarts, budget, slice);
    }

    /// <summary>Starts a run: the window reopens at the first weights.</summary>
    public void Reset()
    {
        Volatile.Write(ref _cursor, 0);
        Volatile.Write(ref _limit, 0);
    }

    /// <summary>Called before step <paramref name="step"/> runs: the window becomes the weights after it, up to the budget ahead.</summary>
    public void Enter(int step)
    {
        long from = _stepStarts[step];
        Volatile.Write(ref _limit, Math.Min(Bytes, from + _budget));
        long c = Volatile.Read(ref _cursor);
        while (c < from)
        {
            long seen = Interlocked.CompareExchange(ref _cursor, from, c);
            if (seen == c)
            {
                break;
            }

            c = seen;
        }
    }

    /// <summary>Issues the prefetches of the next slice of the window, if any is left.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Pump()
    {
        long limit = Volatile.Read(ref _limit);
        if (Volatile.Read(ref _cursor) < limit)
        {
            PumpSlice(limit);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private void PumpSlice(long limit)
    {
        long o = Interlocked.Add(ref _cursor, _slice) - _slice;
        if (o >= limit)
        {
            // Another claim took the window's last slice: give the bytes back unless the cursor moved on since.
            Interlocked.CompareExchange(ref _cursor, o, o + _slice);
            return;
        }

        long end = Math.Min(limit, o + _slice);
        int r = Region(o);
        while (o < end && r < _regions.Length)
        {
            long stop = Math.Min(end, _starts[r + 1]);
            // Create(ops) never builds a window without Sse, but the tests' Create(ops, budget, slice) does (Arm64 CI,
            // #325): there the slices are still claimed and the cursor advances, just no prefetch is issued.
            if (Sse.IsSupported)
            {
                byte* b = (byte*)_regions[r] + (o - _starts[r]);
                for (long n = stop - o, k = 0; k < n; k += 64)
                {
                    Sse.Prefetch1(b + k);
                }
            }

            o = stop;
            r++;
        }
    }

    /// <summary>The region holding offset <paramref name="o"/>.</summary>
    private int Region(long o)
    {
        int lo = 0, hi = _regions.Length - 1;
        while (lo < hi)
        {
            int mid = (lo + hi + 1) >> 1;
            if (_starts[mid] <= o)
            {
                lo = mid;
            }
            else
            {
                hi = mid - 1;
            }
        }

        return lo;
    }
}
