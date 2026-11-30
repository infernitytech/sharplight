using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Liveness-based packing of the activation buffers: those that live beyond a run (inputs, outputs) in the segment's own memory, the others in
// an arena the segments of one compiled graph share.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary>
    /// Assigns every arena buffer an offset: buffers are placed in order of first use, reusing (best fit) the
    /// space of buffers whose last use has passed; pinned buffers (inputs, outputs) live from run to run. With a
    /// <see cref="Runtime.CompileOptions.StateScope"/> the pinned buffers get memory of their own and the others share the scope's
    /// <see cref="CpuSharedArena"/>, taken at the first execution (<see cref="BindSharedArena"/>); without one everything is in one allocation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AllocateArena()
    {
        ShareInPlaceBuffers();
        int end = _steps.Count;
        foreach (var b in _bufs)
        {
            if (b.Pinned)
            {
                b.First = 0;
                b.Last = end;
            }
            else if (b.First == int.MaxValue)
            {
                b.First = 0;
                b.Last = 0;
            }
        }

        _transient = _options.StateScope is { } scope ? _device.SharedArenas.GetOrCreateValue(scope) : null;
        long pinnedBytes = 0;
        if (_transient is not null)
        {
            foreach (var b in _bufs.Where(b => b.Pinned))
            {
                b.ArenaOffset = pinnedBytes;
                pinnedBytes += b.Bytes;
            }
        }

        var order = _bufs.Where(b => _transient is null || !b.Pinned).OrderBy(b => b.First).ToList();
        var free = new List<(long Off, long Size)>();
        var active = new List<Buf>();
        long top = 0;
        int next = 0;
        for (int step = 0; step <= end; step++)
        {
            while (next < order.Count && order[next].First == step)
            {
                var buf = order[next++];
                PlaceBuffer(buf, free, ref top);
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
                    ReleaseBuffer(buf, free);
                }
            }
        }

        _arenaBytes = top;
        _transientBytes = top;
        if (_transient is not null)
        {
            _arenaBytes = pinnedBytes + _transient.Announce(top);
        }

        _arena = Mem.Alloc(Math.Max(_transient is null ? top : pinnedBytes, 64), true);
        foreach (var b in _bufs.Where(b => _transient is null || b.Pinned))
        {
            b.Ptr = _arena + b.ArenaOffset;
        }

        foreach (var r in _allRefs.Where(r => r.Buf.Ptr != null))
        {
            r.P = r.Buf.Ptr + r.Offset * r.ElemSize;
        }
    }

    /// <summary>Takes the shared memory of the transient buffers at the first execution and places them in it.</summary>
    private void BindSharedArena()
    {
        if (_transient is null || _transientMemory is not null)
        {
            return;
        }

        _transientMemory = _transient.Acquire(_transientBytes);
        byte* memory = _transientMemory.Buffer.Ptr;
        foreach (var b in _bufs)
        {
            if (!b.Pinned)
            {
                b.Ptr = memory + b.ArenaOffset;
            }
        }

        foreach (var r in _allRefs)
        {
            r.P = r.Buf.Ptr + r.Offset * r.ElemSize;
        }
    }

    /// <summary>
    /// Records that the op of the step just added may write its output <paramref name="y"/> over its input <paramref name="x"/>
    /// (both whole, same-sized dense arena buffers; <paramref name="otherInputs"/>, the op's other inputs, must not
    /// live in the input's buffer): <see cref="ShareInPlaceBuffers"/> then gives them one buffer when no later
    /// step touches the input's. The op must handle <c>x.P == y.P</c> (skip its copy of the input).
    /// </summary>
    private void OfferInPlace(TRef x, TRef y, params TRef[] otherInputs)
    {
        if (otherInputs.All(o => o.Buf != x.Buf) && x.Buf.InArena && y.Buf.InArena && x.Buf != y.Buf && x.Type == y.Type && x.Offset == 0
            && y.Offset == 0 && x.IsDense && y.IsDense && x.Buf.Bytes == y.Buf.Bytes && x.Dims.SequenceEqual(y.Dims))
        {
            _inPlace.Add((x.Buf, y.Buf, _steps.Count - 1));
        }
    }

    /// <summary>
    /// Merges the output buffer of every offered in-place step into its input buffer when the input buffer's last use is that
    /// step (no later step, view or alias reads it) and it is not a segment input; runs before the arena is packed. Chains
    /// (the R-CNN ScatterElements) merge step by step into one buffer.
    /// </summary>
    private void ShareInPlaceBuffers()
    {
        for (int k = 0; k < _inPlace.Count; k++)
        {
            var (xb, yb, step) = _inPlace[k];
            if (xb.Pinned || xb.Last != step || yb.First != step || !_bufs.Contains(yb))
            {
                continue;
            }

            xb.Last = Math.Max(xb.Last, yb.Last);
            xb.Pinned |= yb.Pinned;
            xb.Name = yb.Name;
            foreach (var r in _allRefs)
            {
                if (r.Buf == yb)
                {
                    r.Buf = xb;
                }
            }

            for (int i = k + 1; i < _inPlace.Count; i++)
            {
                if (_inPlace[i].X == yb)
                {
                    _inPlace[i] = (xb, _inPlace[i].Y, _inPlace[i].Step);
                }
            }

            _bufs.Remove(yb);
        }
    }

    /// <summary>Best-fit placement in the free list; otherwise grows the arena (extending a trailing free block when possible).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PlaceBuffer(Buf buf, List<(long Off, long Size)> free, ref long top)
    {
        int best = -1;
        for (int i = 0; i < free.Count; i++)
        {
            if (free[i].Size >= buf.Bytes && (best < 0 || free[i].Size < free[best].Size))
            {
                best = i;
            }
        }

        if (best >= 0)
        {
            buf.ArenaOffset = free[best].Off;
            long remaining = free[best].Size - buf.Bytes;
            if (remaining > 0)
            {
                free[best] = (free[best].Off + buf.Bytes, remaining);
            }
            else
            {
                free.RemoveAt(best);
            }
        }
        else if (free.Count > 0 && free[^1].Off + free[^1].Size == top)
        {
            buf.ArenaOffset = free[^1].Off;
            top = buf.ArenaOffset + buf.Bytes;
            free.RemoveAt(free.Count - 1);
        }
        else
        {
            buf.ArenaOffset = top;
            top += buf.Bytes;
        }
    }

    /// <summary>Returns the buffer's space to the offset-ordered free list, merging with adjacent free blocks.</summary>
    private static void ReleaseBuffer(Buf buf, List<(long Off, long Size)> free)
    {
        int pos = free.FindIndex(f => f.Off > buf.ArenaOffset);
        if (pos < 0)
        {
            pos = free.Count;
        }

        free.Insert(pos, (buf.ArenaOffset, buf.Bytes));
        if (pos + 1 < free.Count && free[pos].Off + free[pos].Size == free[pos + 1].Off)
        {
            free[pos] = (free[pos].Off, free[pos].Size + free[pos + 1].Size);
            free.RemoveAt(pos + 1);
        }

        if (pos > 0 && free[pos - 1].Off + free[pos - 1].Size == free[pos].Off)
        {
            free[pos - 1] = (free[pos - 1].Off, free[pos - 1].Size + free[pos].Size);
            free.RemoveAt(pos);
        }
    }
}
