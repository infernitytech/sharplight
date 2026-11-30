using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The memory of the activations that live only during a segment's execution, shared by the CPU segments of one compiled graph
/// (<see cref="CompileOptions.StateScope"/>): they run one after another (<see cref="SharedArena{T}"/>). Segments announce their size when
/// they are compiled and take the memory at their first execution, so that it has the size of the largest whatever the order.
/// </summary>
internal sealed unsafe class CpuSharedArena
{
    private readonly SharedArena<Memory> _arena = new();
    private long _bytes;

    /// <summary>A block of zeroed native memory. It comes from <c>calloc</c>: the kernel hands out the pages as they are first touched, so a
    /// first execution does not pay for clearing the bounds' worth of memory, and passes below the bounds never commit it.</summary>
    internal sealed class Memory
    {
        private void* _block;

        public Memory(long bytes)
        {
            _block = NativeMemory.AllocZeroed((nuint)Math.Max(64, bytes) + 63);
            Ptr = (byte*)(((nint)_block + 63) & ~(nint)63);
        }

        /// <summary>The memory, aligned to 64 bytes.</summary>
        public byte* Ptr { get; private set; }

        public void Free()
        {
            NativeMemory.Free(_block);
            _block = null;
            Ptr = null;
        }
    }

    /// <summary>Announces a segment that needs <paramref name="bytes"/>; returns by how much the arena grows for it.</summary>
    public long Announce(long bytes)
    {
        long before = Volatile.Read(ref _bytes);
        while (before < bytes)
        {
            long seen = Interlocked.CompareExchange(ref _bytes, bytes, before);
            if (seen == before)
            {
                return bytes - before;
            }

            before = seen;
        }

        return 0;
    }

    /// <summary>Takes a hold on the memory, of at least <paramref name="bytes"/> bytes.</summary>
    public SharedArenaBuffer<Memory> Acquire(long bytes)
        => _arena.Acquire(Math.Max(bytes, Volatile.Read(ref _bytes)), static n => new Memory(n), static m => m.Free(), out _);
}
