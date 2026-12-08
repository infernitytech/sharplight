namespace Sharplight.Shaders.Lowering;

/// <summary>
/// First-fit allocator for the activation arena (offsets aligned to 256 bytes).
/// <para>
/// With <see cref="FreshLevels"/> &gt; 0 it avoids the bytes freed within that many dependency levels (<see cref="Level"/>): reusing
/// them makes the new writer wait for the old value's last readers (a write-after-read hazard), which splits the launch batches of
/// otherwise independent launches (#589: yolov10n's head lost its split-K workspaces' batch partners after #574 moved a value).
/// Scratch tensors (split-K workspaces, dense copies; freed as soon as their node is lowered) take the first place in a free block or
/// in the free top below the high water that misses those bytes; values (<see cref="FreshValues"/>) only look in the free blocks,
/// since placing them in the top changed the fragmentation and grew arenas by up to 58 % (vit-base). Without such a place both take
/// plain first fit. Values skipping fresh blocks still move later placements: of 67 ONNX models on CUDA, 20 arenas grew (up to 14 %,
/// dpt-hybrid-midas), 9 shrank (benchmarks §271).
/// </para>
/// <para>
/// Bytes whose accesses all come from ancestors of the writer (<see cref="Settled"/>) are not fresh: their write-after-read order is
/// already implied, and skipping them only moved values away from warm L2 lines (#595: yolov3-12 +0.9 %, dpt-hybrid-midas +0.7 % GPU
/// time, also with concurrent launches off).
/// </para>
/// </summary>
internal sealed class ActivationAllocator
{
    private readonly SortedList<long, long> _free = [];   // offset → size
    private readonly Dictionary<object, (long Off, long Size)> _live = [];

    /// <summary>Byte ranges freed at a level that may still be fresh (pruned as the levels move on).</summary>
    private readonly List<(long Start, long End, int Level, object? Owner)> _recent = [];

    /// <summary>The fresh ranges that count for the current allocation (those whose owner is not <see cref="Settled"/>).</summary>
    private readonly List<(long Start, long End, int Level, object? Owner)> _fresh = [];
    private long _top, _high;

    /// <summary>Creates an allocator.</summary>
    /// <param name="freshLevels">See <see cref="FreshLevels"/>.</param>
    /// <param name="freshValues">See <see cref="FreshValues"/>.</param>
    public ActivationAllocator(int freshLevels = 0, bool freshValues = false)
    {
        FreshLevels = freshLevels;
        FreshValues = freshValues;
    }

    public long HighWater => _high;

    /// <summary>Bytes freed at a level greater than <see cref="Level"/> minus this are fresh (0: plain first fit for everything).</summary>
    public int FreshLevels { get; }

    /// <summary>Values (not only scratch tensors) avoid fresh bytes too, in the free blocks only (not the free top).</summary>
    public bool FreshValues { get; }

    /// <summary>The dependency level being lowered: stamps freed bytes and decides which are fresh.</summary>
    public int Level { get; set; }

    /// <summary>
    /// True when every access to the bytes of a freed allocation (the owner passed to <see cref="Free"/>) is ordered before the writer
    /// being placed anyway (#595: its launches are ancestors of the current unit). Reusing such bytes adds no hazard, and plain first fit
    /// keeps them: they are still in L2 and their dead lines need no write-back. Null, or an owner of null: every fresh range counts.
    /// </summary>
    public Func<object, bool>? Settled { get; set; }

    /// <summary>
    /// The <see cref="Settled"/> functions of other placement rules (a null entry: every fresh range counts) whose choices are compared with
    /// this rule's at every placement that avoids fresh bytes; <see cref="Disagreed"/> records which of them ever chose another place.
    /// A rule that never did would lower the segment exactly as this one does (#608).
    /// </summary>
    public IReadOnlyList<Func<object, bool>?> Probes
    {
        get => _probes;
        set
        {
            _probes = value;
            Disagreed = new bool[value.Count];
        }
    }

    private IReadOnlyList<Func<object, bool>?> _probes = [];

    /// <summary>Per entry of <see cref="Probes"/>: that rule chose another place at least once.</summary>
    public bool[] Disagreed { get; private set; } = [];

    /// <summary>Places <paramref name="v"/>'s <paramref name="bytes"/>.</summary>
    /// <param name="v">The allocation's key (for <see cref="Free"/>).</param>
    /// <param name="bytes">Its size.</param>
    /// <param name="scratch">A scratch tensor freed when its node is lowered (see the class remarks).</param>
    public long Allocate(object v, long bytes, bool scratch = false)
    {
        bytes = (bytes + 255) & ~255L;
        long off = FreshLevels > 0 && (scratch || FreshValues) ? AwayFromFresh(bytes, blocksOnly: !scratch) : -1;
        if (off < 0)
        {
            off = FirstFit(bytes);
        }

        if (off < 0)
        {
            off = _top;
            _top += bytes;
            _high = Math.Max(_high, _top);
        }

        _live[v] = (off, bytes);
        return off;
    }

    /// <summary>Plain first fit in the free blocks; -1 when none is large enough.</summary>
    private long FirstFit(long bytes)
    {
        for (int i = 0; i < _free.Count; i++)
        {
            if (_free.Values[i] >= bytes)
            {
                long off = _free.Keys[i];
                Take(i, off, bytes);
                return off;
            }
        }

        return -1;
    }

    /// <summary>
    /// The first place of <paramref name="bytes"/> in a free block, or (unless <paramref name="blocksOnly"/>) the free top below the high
    /// water, that misses every fresh range; -1 when there is none.
    /// </summary>
    private long AwayFromFresh(long bytes, bool blocksOnly)
    {
        _recent.RemoveAll(r => r.Level <= Level - FreshLevels);
        var (at, block) = FindAwayFromFresh(bytes, blocksOnly, Settled);
        for (int k = 0; k < _probes.Count; k++)
        {
            if (!Disagreed[k] && FindAwayFromFresh(bytes, blocksOnly, _probes[k]).At != at)
            {
                Disagreed[k] = true;
            }
        }

        if (at < 0)
        {
            return -1;
        }

        if (block >= 0)
        {
            Take(block, at, bytes);
            return at;
        }

        if (at > _top)
        {
            AddFree(_top, at - _top);
        }

        _top = at + bytes;
        return at;
    }

    /// <summary>
    /// Where <see cref="AwayFromFresh"/> would place <paramref name="bytes"/> when <paramref name="settled"/> decides which owners are not
    /// fresh, without taking the place: the offset (-1: none) and the free block holding it (-1: the free top).
    /// </summary>
    private (long At, int Block) FindAwayFromFresh(long bytes, bool blocksOnly, Func<object, bool>? settled)
    {
        _fresh.Clear();
        foreach (var r in _recent)
        {
            if (r.Owner is null || settled is null || !settled(r.Owner))
            {
                _fresh.Add(r);
            }
        }

        if (_fresh.Count == 0)
        {
            return (-1, -1);
        }

        for (int i = 0; i < _free.Count; i++)
        {
            long start = _free.Keys[i];
            long at = FirstMiss(start, start + _free.Values[i], bytes);
            if (at >= 0)
            {
                return (at, i);
            }
        }

        return (blocksOnly ? -1 : FirstMiss(_top, _high, bytes), -1);
    }

    /// <summary>The lowest offset in [<paramref name="start"/>, <paramref name="end"/>) where <paramref name="bytes"/> overlap no fresh range; -1 when there is none.</summary>
    private long FirstMiss(long start, long end, long bytes)
    {
        long at = start;
        bool moved = true;
        while (moved && at + bytes <= end)
        {
            moved = false;
            foreach (var (s, e, _, _) in _fresh)
            {
                if (s < at + bytes && at < e)
                {
                    at = e;   // ranges are allocations, so 256-byte aligned
                    moved = true;
                }
            }
        }

        return at + bytes <= end ? at : -1;
    }

    /// <summary>Takes [<paramref name="at"/>, +<paramref name="bytes"/>) out of free block <paramref name="index"/>.</summary>
    private void Take(int index, long at, long bytes)
    {
        long start = _free.Keys[index];
        long end = start + _free.Values[index];
        _free.RemoveAt(index);
        if (at > start)
        {
            _free.Add(start, at - start);
        }

        if (at + bytes < end)
        {
            _free.Add(at + bytes, end - at - bytes);
        }
    }

    /// <summary>Frees <paramref name="v"/>'s bytes.</summary>
    /// <param name="v">The allocation's key.</param>
    /// <param name="owner">Who accessed the bytes, for <see cref="Settled"/> (null: always fresh).</param>
    /// <param name="fresh">False: the bytes never count as freshly freed (the next allocation may take them at once).</param>
    public void Free(object v, object? owner = null, bool fresh = true)
    {
        if (!_live.Remove(v, out var a))
        {
            return;
        }

        if (fresh && FreshLevels > 0)
        {
            if (_recent.Count >= 256)
            {
                _recent.RemoveAll(r => r.Level <= Level - FreshLevels);
            }

            _recent.Add((a.Off, a.Off + a.Size, Level, owner));
        }

        AddFree(a.Off, a.Size);
        // shrink the top
        if (_free.Count > 0 && _free.Keys[^1] + _free.Values[^1] == _top)
        {
            _top = _free.Keys[^1];
            _free.RemoveAt(_free.Count - 1);
        }
    }

    /// <summary>
    /// Adds a free block and coalesces it with its neighbours. The free list holds no adjacent blocks (every block enters here), so only the
    /// new block's neighbours can merge (#1952: a scan of the whole list per free was quadratic in the free blocks).
    /// </summary>
    private void AddFree(long off, long size)
    {
        _free.Add(off, size);
        int i = _free.IndexOfKey(off);
        if (i + 1 < _free.Count && off + size == _free.Keys[i + 1])
        {
            size += _free.Values[i + 1];
            _free.RemoveAt(i + 1);
            _free.SetValueAtIndex(i, size);
        }

        if (i > 0 && _free.Keys[i - 1] + _free.Values[i - 1] == off)
        {
            _free.SetValueAtIndex(i - 1, _free.Values[i - 1] + size);
            _free.RemoveAt(i);
        }
    }
}
