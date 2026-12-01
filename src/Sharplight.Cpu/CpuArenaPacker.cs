using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

/// <summary>
/// Offsets of the activation buffers of one segment, placed in order of first use into the space of buffers whose last use has
/// passed (best fit). Best fit alone keeps the arena small but ignores which free bytes are still in the caches: where free
/// blocks have merged, a result of many megabytes lands on memory untouched for tens of megabytes of writes. The recent-space
/// mode places buffers of at least <see cref="RecentSpaceBytes"/> on the most recently released bytes instead: at the low or high
/// end of any free block they fit. <see cref="Pack"/> takes that layout when it costs at most 1 / <see cref="MaxGrowthDivisor"/> more memory (#505).
/// </summary>
internal sealed class CpuArenaPacker
{
    /// <summary>Smallest buffer placed by recency. Smaller ones would only make the arena larger: several of them fit a 32 MB L3 anyway.</summary>
    internal const long RecentSpaceBytes = 16L << 20;

    /// <summary>The recent-space layout may be 1/8 larger than the best-fit layout.</summary>
    internal const int MaxGrowthDivisor = 8;

    /// <summary>Bytes written since a release from which on the released bytes count as equally cold (they left any L3).</summary>
    private const long ColdDistance = 64L << 20;

    private readonly bool _recentSpace;
    /// <summary>Free blocks, ordered by offset, no two adjacent.</summary>
    private readonly List<(long Off, long Size)> _free = [];
    /// <summary>Released byte ranges with the clock of their release, disjoint and ordered by offset.</summary>
    private List<(long Start, long End, long Time)> _released = [];
    /// <summary>Bytes of buffers placed so far (what the steps wrote, roughly).</summary>
    private long _clock;
    private long _top;

    private CpuArenaPacker(bool recentSpace) => _recentSpace = recentSpace;

    /// <summary>Sets <see cref="Buf.ArenaOffset"/> of <paramref name="bufs"/> (their First / Last are final; steps 0..<paramref name="end"/>); returns the arena's size.</summary>
    /// <param name="bufs">The buffers to place.</param>
    /// <param name="end">Index after the last step.</param>
    /// <param name="recentSpace">Whether the recent-space layout may be taken.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Pack(IEnumerable<Buf> bufs, int end, bool recentSpace)
    {
        var order = bufs.OrderBy(b => b.First).ToList();
        long bytes = new CpuArenaPacker(false).Run(order, end);
        if (!recentSpace || !order.Exists(b => b.Bytes >= RecentSpaceBytes))
        {
            return bytes;
        }

        var bestFit = order.Select(b => b.ArenaOffset).ToList();
        long recent = new CpuArenaPacker(true).Run(order, end);
        if (recent <= bytes + bytes / MaxGrowthDivisor)
        {
            return recent;
        }

        for (int i = 0; i < order.Count; i++)
        {
            order[i].ArenaOffset = bestFit[i];
        }

        return bytes;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private long Run(List<Buf> order, int end)
    {
        var active = new List<Buf>();
        int next = 0;
        for (int step = 0; step <= end; step++)
        {
            while (next < order.Count && order[next].First == step)
            {
                var buf = order[next++];
                Place(buf);
                _clock += buf.Bytes;
                active.Add(buf);
            }

            for (int i = active.Count - 1; i >= 0; i--)
            {
                var buf = active[i];
                if (buf.Last > step)
                {
                    continue;
                }

                active.RemoveAt(i);
                if (!buf.Pinned)
                {
                    Release(buf);
                }
            }
        }

        return _top;
    }

    /// <summary>Places the buffer in the free list; otherwise grows the arena (extending a trailing free block when possible).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Place(Buf buf)
    {
        int best = -1;
        for (int i = 0; i < _free.Count; i++)
        {
            if (_free[i].Size >= buf.Bytes && (best < 0 || _free[i].Size < _free[best].Size))
            {
                best = i;
            }
        }

        if (best >= 0)
        {
            long offset = _free[best].Off;
            if (_recentSpace && buf.Bytes >= RecentSpaceBytes)
            {
                (best, offset) = MostRecent(buf.Bytes);
            }

            Take(best, offset, buf);
        }
        else if (_free.Count > 0 && _free[^1].Off + _free[^1].Size == _top)
        {
            buf.ArenaOffset = _free[^1].Off;
            _top = buf.ArenaOffset + buf.Bytes;
            _free.RemoveAt(_free.Count - 1);
        }
        else
        {
            buf.ArenaOffset = _top;
            _top += buf.Bytes;
        }
    }

    /// <summary>Puts <paramref name="buf"/> at <paramref name="offset"/>, an end of free block <paramref name="block"/>.</summary>
    private void Take(int block, long offset, Buf buf)
    {
        buf.ArenaOffset = offset;
        var (off, size) = _free[block];
        long remaining = size - buf.Bytes;
        if (remaining > 0)
        {
            _free[block] = (offset == off ? off + buf.Bytes : off, remaining);
        }
        else
        {
            _free.RemoveAt(block);
        }
    }

    /// <summary>The end of a free block of at least <paramref name="bytes"/> whose bytes were released most recently (the smaller block of two equal ones).</summary>
    private (int Block, long Offset) MostRecent(long bytes)
    {
        int block = -1;
        long offset = 0;
        double age = double.MaxValue;
        for (int i = 0; i < _free.Count; i++)
        {
            var (off, size) = _free[i];
            if (size < bytes)
            {
                continue;
            }

            for (int high = 0; high < (size > bytes ? 2 : 1); high++)
            {
                long o = high == 0 ? off : off + size - bytes;
                double a = Age(o, o + bytes);
                if (block < 0 || a < age || (a == age && size < _free[block].Size))
                {
                    (block, offset, age) = (i, o, a);
                }
            }
        }

        return (block, offset);
    }

    /// <summary>Mean over the bytes of [<paramref name="start"/>, <paramref name="end"/>) of the bytes written since their release.</summary>
    private double Age(long start, long end)
    {
        double sum = 0;
        foreach (var (s, e, time) in _released)
        {
            long bytes = Math.Min(end, e) - Math.Max(start, s);
            if (bytes > 0)
            {
                sum += (double)bytes * Math.Min(ColdDistance, _clock - time);
            }
        }

        return sum / (end - start);
    }

    /// <summary>Returns the buffer's space to the offset-ordered free list, merging with adjacent free blocks.</summary>
    private void Release(Buf buf)
    {
        if (_recentSpace)
        {
            Stamp(buf.ArenaOffset, buf.ArenaOffset + buf.Bytes);
        }

        int pos = _free.FindIndex(f => f.Off > buf.ArenaOffset);
        if (pos < 0)
        {
            pos = _free.Count;
        }

        _free.Insert(pos, (buf.ArenaOffset, buf.Bytes));
        if (pos + 1 < _free.Count && _free[pos].Off + _free[pos].Size == _free[pos + 1].Off)
        {
            _free[pos] = (_free[pos].Off, _free[pos].Size + _free[pos + 1].Size);
            _free.RemoveAt(pos + 1);
        }

        if (pos > 0 && _free[pos - 1].Off + _free[pos - 1].Size == _free[pos].Off)
        {
            _free[pos - 1] = (_free[pos - 1].Off, _free[pos - 1].Size + _free[pos].Size);
            _free.RemoveAt(pos);
        }
    }

    /// <summary>Records the release of [<paramref name="start"/>, <paramref name="end"/>) now, over earlier releases of those bytes.</summary>
    private void Stamp(long start, long end)
    {
        if (start == end)
        {
            return;
        }

        var ranges = new List<(long Start, long End, long Time)>(_released.Count + 2);
        bool added = false;
        foreach (var r in _released)
        {
            if (r.Start < start)
            {
                ranges.Add((r.Start, Math.Min(r.End, start), r.Time));
            }

            if (!added && r.End > start)
            {
                ranges.Add((start, end, _clock));
                added = true;
            }

            if (r.End > end)
            {
                ranges.Add((Math.Max(r.Start, end), r.End, r.Time));
            }
        }

        if (!added)
        {
            ranges.Add((start, end, _clock));
        }

        _released = ranges;
    }
}
