using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Liveness-based packing of the activation buffers: those that live beyond a run (inputs, outputs) in the segment's own memory, the others in
// an arena the segments of one compiled graph share.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary>
    /// Assigns every arena buffer an offset: buffers are placed in order of first use, reusing the
    /// space of buffers whose last use has passed (<see cref="CpuArenaPacker"/>); pinned buffers (inputs, outputs) live from run to run. With a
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

        long top = CpuArenaPacker.Pack(_bufs.Where(b => _transient is null || !b.Pinned), end, !DiagnosticSwitches.NoArenaRecentSpace);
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
}
