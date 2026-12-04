using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Cuda.Interop;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Cuda;

/// <summary>
/// Copies pageable host memory (mapped expert banks the driver cannot page-lock, #1427; used by sparse expert compilations with
/// <c>SHARPLIGHT_CUDA_STAGED_COPIES=1</c>) to the device without taking the calling thread:
/// the bytes are gathered into one of two page-locked staging slots by a host function on the copier's own stream
/// (<c>cuLaunchHostFunc</c>, run by the driver's callback thread), and the upload stream copies them from there. While the GPU copies one
/// slot, the callback fills the other. Each fill waits for the copies out of its slot; each slot's copies wait for its fill.
/// </summary>
/// <remarks>
/// The source is read when the fill runs, not when <see cref="Add"/> is called, so it must stay unchanged until the upload stream passed
/// the copies (mapped weights; held expert cache slots). Not thread-safe: callers hold <see cref="CudaDevice.StreamLock"/>.
/// </remarks>
internal sealed unsafe class CudaStagedCopier : IDisposable
{
    private const long MaxSlotBytes = 32L << 20;
    private const long MinSlotBytes = 1L << 20;
    private const int SlotCount = 2;
    /// <summary>Bytes of a slot one load thread fills.</summary>
    private const long FillPartBytes = 2L << 20;

    private readonly CudaDevice _dev;
    private readonly byte*[] _slots = new byte*[SlotCount];
    private readonly nint[] _filled = new nint[SlotCount];
    private readonly nint[] _done = new nint[SlotCount];
    private readonly nint _fillStream;
    /// <summary>The copies gathered into the next slot: destination, source, bytes (offsets in the slot follow in order).</summary>
    private readonly List<(ulong Destination, nint Source, long Bytes)> _pending = [];
    private long _pendingBytes;
    private int _next;

    private CudaStagedCopier(CudaDevice dev, long slotBytes, byte* first, byte* second)
    {
        _dev = dev;
        SlotBytes = slotBytes;
        _slots[0] = first;
        _slots[1] = second;
        nint stream;
        CudaApi.Check(CudaApi.cuStreamCreate(&stream, CudaApi.StreamNonBlocking), "cuStreamCreate");
        _fillStream = stream;
        for (int i = 0; i < SlotCount; i++)
        {
            nint filled, done;
            CudaApi.Check(CudaApi.cuEventCreate(&filled, CudaApi.EventDisableTiming), "cuEventCreate");
            _filled[i] = filled;
            CudaApi.Check(CudaApi.cuEventCreate(&done, CudaApi.EventDisableTiming), "cuEventCreate");
            _done[i] = done;
        }
    }

    /// <summary>Bytes per staging slot.</summary>
    internal long SlotBytes { get; }

    /// <summary>
    /// A copier with two page-locked slots of up to <see cref="MaxSlotBytes"/> (halved while the system or
    /// <see cref="DeviceMemoryLimits.PinnedHostMemory"/> refuses, down to <see cref="MinSlotBytes"/>), or null. The context must be current.
    /// </summary>
    internal static CudaStagedCopier? TryCreate(CudaDevice dev)
    {
        for (long size = DeviceMemoryLimits.Apply(MaxSlotBytes, dev.Limits.MaxAllocation); size >= MinSlotBytes; size /= 2)
        {
            byte* first = dev.TryAllocatePinned(size);
            if (first == null)
            {
                continue;
            }

            byte* second = dev.TryAllocatePinned(size);
            if (second == null)
            {
                dev.FreeHost(first, size, pinned: true);
                continue;
            }

            try
            {
                return new CudaStagedCopier(dev, size, first, second);
            }
            catch
            {
                dev.FreeHost(first, size, pinned: true);
                dev.FreeHost(second, size, pinned: true);
                throw;
            }
        }

        return null;
    }

    /// <summary>
    /// Adds a copy of <paramref name="bytes"/> at <paramref name="source"/> to <paramref name="destination"/>; queued on the upload stream
    /// when a slot is full or at <see cref="Flush"/>.
    /// </summary>
    internal void Add(ulong destination, nint source, long bytes)
    {
        while (bytes > 0)
        {
            if (_pendingBytes == SlotBytes)
            {
                Flush();
            }

            long part = Math.Min(bytes, SlotBytes - _pendingBytes);
            _pending.Add((destination, source, part));
            _pendingBytes += part;
            destination += (ulong)part;
            source += (nint)part;
            bytes -= part;
        }
    }

    /// <summary>Queues the copies added since the last flush: their fill on the copier's stream, the copies on the upload stream.</summary>
    internal void Flush()
    {
        if (_pending.Count == 0)
        {
            return;
        }

        int slot = _next;
        byte* staging = _slots[slot];
        // The descriptor is freed by the fill once it ran.
        var fill = (FillPiece*)NativeMemory.Alloc((nuint)(sizeof(FillPiece) * (_pending.Count + 1)));
        fill[0] = new FillPiece { Source = (nint)staging, Bytes = _pending.Count };
        long offset = 0;
        for (int i = 0; i < _pending.Count; i++)
        {
            fill[i + 1] = new FillPiece { Source = _pending[i].Source, Bytes = _pending[i].Bytes };
        }

        try
        {
            // The slot is free once the copies queued from it last time are done.
            CudaApi.Check(CudaApi.cuStreamWaitEvent(_fillStream, _done[slot], 0), "cuStreamWaitEvent");
            CudaApi.Check(CudaApi.cuLaunchHostFunc(_fillStream, &Fill, fill), "cuLaunchHostFunc");
        }
        catch
        {
            NativeMemory.Free(fill);
            throw;
        }

        CudaApi.Check(CudaApi.cuEventRecord(_filled[slot], _fillStream), "cuEventRecord");
        CudaApi.Check(CudaApi.cuStreamWaitEvent(_dev.Stream, _filled[slot], 0), "cuStreamWaitEvent");
        foreach (var (destination, _, bytes) in _pending)
        {
            CudaApi.Check(CudaApi.cuMemcpyHtoDAsync(destination, staging + offset, (nuint)bytes, _dev.Stream), "cuMemcpyHtoDAsync");
            offset += bytes;
        }

        CudaApi.Check(CudaApi.cuEventRecord(_done[slot], _dev.Stream), "cuEventRecord");
        _pending.Clear();
        _pendingBytes = 0;
        _next = (slot + 1) % SlotCount;
    }

    /// <summary>
    /// The host function of a fill: the first entry holds the slot (<see cref="FillPiece.Source"/>) and the piece count, the others the
    /// pieces, which follow each other in the slot. Makes no CUDA calls (host functions must not). The slot is copied in parts of
    /// <see cref="FillPartBytes"/> on the load threads, as the staging uploader copies (with fills on one thread, split decode of
    /// Qwen3.6-35B-A3B on the RTX 4090 was slower still; docs/benchmarks/1427.md).
    /// </summary>
    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void Fill(void* data)
    {
        var fill = (FillPiece*)data;
        long count = fill[0].Bytes;
        long total = 0;
        for (long i = 1; i <= count; i++)
        {
            total += fill[i].Bytes;
        }

        if (total <= FillPartBytes)
        {
            FillPart(fill, 0, total);
        }
        else
        {
            nint descriptor = (nint)fill;
            Parallel.For(0, (total + FillPartBytes - 1) / FillPartBytes, LoadThreads.Options,
                part => FillPart((FillPiece*)descriptor, part * FillPartBytes, Math.Min(total, (part + 1) * FillPartBytes)));
        }

        NativeMemory.Free(data);
    }

    /// <summary>Copies bytes [<paramref name="from"/>, <paramref name="to"/>) of a fill's slot from the pieces that land there.</summary>
    private static void FillPart(FillPiece* fill, long from, long to)
    {
        byte* slot = (byte*)fill[0].Source;
        long count = fill[0].Bytes;
        long offset = 0;
        for (long i = 1; i <= count && offset < to; i++)
        {
            long end = offset + fill[i].Bytes;
            long first = Math.Max(offset, from);
            long last = Math.Min(end, to);
            if (last > first)
            {
                Buffer.MemoryCopy((byte*)fill[i].Source + (first - offset), slot + first, last - first, last - first);
            }

            offset = end;
        }
    }

    /// <summary>Waits for the queued fills and copies, then frees the slots, events and stream.</summary>
    public void Dispose()
    {
        // A context reset after a loss took the stream, events and page-locked slots with it.
        if (!_dev.IsDisposed)
        {
            CudaApi.cuStreamSynchronize(_fillStream);
            CudaApi.cuStreamSynchronize(_dev.Stream);
            for (int i = 0; i < SlotCount; i++)
            {
                CudaApi.cuEventDestroy(_filled[i]);
                CudaApi.cuEventDestroy(_done[i]);
            }

            CudaApi.cuStreamDestroy(_fillStream);
        }

        for (int i = 0; i < SlotCount; i++)
        {
            _dev.FreeHost(_slots[i], SlotBytes, pinned: true);
            _slots[i] = null;
        }
    }

    /// <summary>One piece of a fill: its source and bytes (the first entry of a fill: the slot and the piece count).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct FillPiece
    {
        public nint Source;
        public long Bytes;
    }
}
