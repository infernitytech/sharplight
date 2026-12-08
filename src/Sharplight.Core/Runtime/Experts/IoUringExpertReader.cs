using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// Reads through one io_uring (Linux 5.6+, raw system calls, no liburing): the reads of a batch are queued as <c>IORING_OP_READ</c> entries,
/// up to the reader's depth in flight, on files opened with <c>O_DIRECT</c>; a reaper thread waits for completions, finishes the batches and
/// queues what did not fit. Created through <see cref="TryCreate"/>, which fails where the kernel or a seccomp profile refuses io_uring.
/// </summary>
/// <remarks>
/// The ring has room for <see cref="ExpertReadTuning.MaxDepth"/> reads (or the depth asked for, if more); the reads in flight are capped in
/// software at the depth, which <see cref="TryWiden"/> raises up to the ring's room (the store's probe does on a drive whose reads wait on a
/// latency, docs/benchmarks.md section 157). A diagnostic latency per read (<see cref="ExpertReaders.ReadLatencyVariable"/> with
/// <c>SHARPLIGHT_EXPERT_READER=io_uring</c>) puts a kernel timeout linked ahead of every read (<c>IORING_OP_TIMEOUT</c> with
/// <c>IORING_TIMEOUT_ETIME_SUCCESS</c>, Linux 5.16+): the read holds its place in flight for the latency, like a read from a network volume.
/// A diagnostic bandwidth limit (<see cref="ExpertReaders.ReadLimitVariable"/> with <c>SHARPLIGHT_EXPERT_READER=io_uring</c>) paces the
/// completions: a read gets its due time on one channel of that bandwidth when it enters the ring, and the reaper holds a read that
/// completed earlier until then, its place in flight taken. The transfers overlap the pacing, so a drive faster than the limit delivers it
/// (docs/benchmarks.md section 230). The reaper's timed wait needs <c>IORING_FEAT_EXT_ARG</c> (Linux 5.11+).
/// </remarks>
internal sealed unsafe class IoUringExpertReader : IExpertReader
{
    private const long SetupSyscall = 425;
    private const long EnterSyscall = 426;
    private const uint EnterGetEvents = 1;
    private const uint EnterExtArg = 1 << 3;
    private const uint FeatExtArg = 1 << 8;
    private const int TimerExpired = 62;
    private const byte OpNop = 0;
    private const byte OpRead = 22;
    private const byte OpTimeout = 11;
    private const byte SqeLink = 1 << 2;
    private const uint TimeoutEtimeSuccess = 1 << 5;
    private const ulong TimeoutUserData = 1UL << 62;
    private const long SqRingOffset = 0;
    private const long CqRingOffset = 0x8000000;
    private const long SqesOffset = 0x10000000;
    private const int ProtReadWrite = 3;
    private const int MapSharedPopulate = 0x01 | 0x8000;
    private const int Interrupted = 4;
    private const ulong WakeUserData = ulong.MaxValue;
    private const int SqeBytes = 64;
    private const int CqeBytes = 16;

    private readonly int _ring;
    private readonly nint _sqMap;
    private readonly nuint _sqMapBytes;
    private readonly nint _cqMap;
    private readonly nuint _cqMapBytes;
    private readonly nint _sqes;
    private readonly nuint _sqesBytes;
    private readonly uint* _sqTail;
    private readonly uint _sqMask;
    private readonly uint* _sqArray;
    private readonly uint* _cqHead;
    private readonly uint* _cqTail;
    private readonly uint _cqMask;
    private readonly byte* _cqes;
    private readonly int _capacity;
    private readonly long* _latency;
    private readonly double _ticksPerByte;
    private readonly long _latencyTicks;
    private readonly bool _direct;
    private readonly PriorityQueue<(Pending Read, int Result), long> _held = new();
    /// <summary>When the emulated channel has delivered every read in the ring (Stopwatch ticks).</summary>
    private long _channelFree;
    private int _depth;
    private readonly Lock _lock = new();
    private readonly Pending?[] _inFlight;
    private readonly Stack<int> _freeTags = new();
    private readonly Queue<Pending> _waiting = new();
    private readonly Thread _reaper;
    private volatile bool _disposed;

    /// <summary>A read in the ring (or waiting for room), with what is still to read after a short completion.</summary>
    private sealed class Pending(ExpertRead read, ExpertReadBatch batch)
    {
        public ExpertRead Read { get; } = read;
        public ExpertReadBatch Batch { get; } = batch;
        public long Done { get; set; }
        public int Tag { get; set; }
        public long Due { get; set; }
    }

    private IoUringExpertReader(int ring, in Parameters p, int depth, int capacity, long latencyNanoseconds, double bytesPerSecond, bool direct)
    {
        _ring = ring;
        _direct = direct;
        _capacity = capacity;
        _depth = Math.Clamp(depth, 1, capacity);
        _ticksPerByte = bytesPerSecond > 0 ? Stopwatch.Frequency / bytesPerSecond : 0;
        _latencyTicks = (long)(latencyNanoseconds * 1e-9 * Stopwatch.Frequency);
        if (latencyNanoseconds > 0)
        {
            // struct __kernel_timespec; the kernel copies it when it prepares a timeout, the ring keeps it for its lifetime anyway.
            _latency = (long*)NativeMemory.Alloc(2 * sizeof(long));
            _latency[0] = latencyNanoseconds / 1_000_000_000;
            _latency[1] = latencyNanoseconds % 1_000_000_000;
        }

        _sqMapBytes = p.SqOffsets.Array + p.SqEntries * sizeof(uint);
        _cqMapBytes = p.CqOffsets.Cqes + p.CqEntries * (uint)CqeBytes;
        _sqesBytes = p.SqEntries * (nuint)SqeBytes;
        _sqMap = Map(_sqMapBytes, SqRingOffset);
        _cqMap = Map(_cqMapBytes, CqRingOffset);
        _sqes = Map(_sqesBytes, SqesOffset);
        byte* sq = (byte*)_sqMap;
        byte* cq = (byte*)_cqMap;
        _sqTail = (uint*)(sq + p.SqOffsets.Tail);
        _sqMask = *(uint*)(sq + p.SqOffsets.RingMask);
        _sqArray = (uint*)(sq + p.SqOffsets.Array);
        _cqHead = (uint*)(cq + p.CqOffsets.Head);
        _cqTail = (uint*)(cq + p.CqOffsets.Tail);
        _cqMask = *(uint*)(cq + p.CqOffsets.RingMask);
        _cqes = cq + p.CqOffsets.Cqes;
        _inFlight = new Pending?[capacity];
        for (int i = capacity - 1; i >= 0; i--)
        {
            _freeTags.Push(i);
        }

        _reaper = new Thread(Reap) { IsBackground = true, Name = "Sharplight io_uring reaper" };
        _reaper.Start();
    }

    /// <inheritdoc/>
    public string Name => $"io_uring qd{Depth}"
        + (_ticksPerByte > 0 ? $", limited to {Stopwatch.Frequency / _ticksPerByte / 1e6:0} MB/s" : "")
        + (_latency != null ? $", {(_latency[0] * 1_000_000_000 + _latency[1]) / 1000} us latency" : "");

    /// <inheritdoc/>
    public int Depth => Volatile.Read(ref _depth);

    /// <summary>Reads the ring has room for: the most <see cref="TryWiden"/> raises the depth to.</summary>
    public int Capacity => _capacity;

    /// <inheritdoc/>
    /// <remarks>Raises the cap on the reads in flight, up to <see cref="Capacity"/>; the reader never gets narrower.</remarks>
    public bool TryWiden(int depth)
    {
        lock (_lock)
        {
            if (_disposed || (depth > _depth && _depth >= _capacity))
            {
                return false;
            }

            if (depth > _depth)
            {
                Volatile.Write(ref _depth, Math.Min(depth, _capacity));
                SubmitWaiting();
            }

            return true;
        }
    }

    /// <inheritdoc/>
    public bool SupportsDeviceDestinations => false;

    /// <summary>
    /// Sets up a ring with room for <paramref name="depth"/> reads and at least <see cref="ExpertReadTuning.MaxDepth"/>, or says why io_uring is
    /// unavailable.
    /// </summary>
    /// <param name="depth">Reads in flight at most until <see cref="TryWiden"/> raises it.</param>
    /// <param name="reader">The reader, or null.</param>
    /// <param name="reason">Why it failed, or null.</param>
    /// <param name="latencySeconds">An emulated latency per read (a diagnostic), or 0 for none.</param>
    /// <param name="bytesPerSecond">An emulated bandwidth (a diagnostic), or 0 for none.</param>
    /// <param name="direct">
    /// Whether to open the files with <c>O_DIRECT</c>. Tests of an emulated drive turn it off, so that the real drive's reads come from the page
    /// cache and add nothing to the emulated times (issue #2177).
    /// </param>
    public static bool TryCreate(int depth, out IoUringExpertReader? reader, out string? reason, double latencySeconds = 0,
        double bytesPerSecond = 0, bool direct = true)
    {
        reader = null;
        reason = null;
        if (!OperatingSystem.IsLinux())
        {
            reason = "not Linux";
            return false;
        }

        depth = Math.Max(1, depth);
        int capacity = Math.Max(depth, ExpertReadTuning.MaxDepth);
        long latency = (long)(Math.Max(0, latencySeconds) * 1e9);
        // A read with a latency takes two entries (the timeout and the read linked to it).
        uint entries = (uint)(latency > 0 ? 2 * capacity : capacity);
        var p = default(Parameters);
        long fd = LinuxFileNative.Syscall(SetupSyscall, entries, (long)&p, 0, 0, 0, 0);
        if (fd < 0)
        {
            int errno = Marshal.GetLastPInvokeError();
            reason = errno switch
            {
                1 => "io_uring_setup: EPERM (blocked by a seccomp profile or kernel.io_uring_disabled)",
                38 => "io_uring_setup: ENOSYS (kernel without io_uring)",
                _ => $"io_uring_setup: errno {errno}",
            };
            return false;
        }

        if (bytesPerSecond > 0 && (p.Features & FeatExtArg) == 0)
        {
            LinuxFileNative.Close((int)fd);
            reason = "the bandwidth limit needs Linux 5.11+ (IORING_FEAT_EXT_ARG)";
            return false;
        }

        try
        {
            capacity = (int)Math.Min(p.SqEntries / (latency > 0 ? 2u : 1u), (uint)capacity);
            reader = new IoUringExpertReader((int)fd, p, depth, capacity, latency, bytesPerSecond, direct);
            return true;
        }
        catch (Exception e)
        {
            LinuxFileNative.Close((int)fd);
            reason = $"io_uring ring mapping failed: {e.Message}";
            return false;
        }
    }

    /// <inheritdoc/>
    public IExpertFile Open(string path) => ExpertFileHandle.Open(path, _direct);

    /// <inheritdoc/>
    public ExpertReadBatch Submit(ReadOnlySpan<ExpertRead> reads)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var batch = new ExpertReadBatch(reads.Length);
        lock (_lock)
        {
            foreach (var read in reads)
            {
                if (read.Destination.HostAddress == 0)
                {
                    batch.FailRead(new NotSupportedException("The io_uring expert reader reads into host memory only."));
                    continue;
                }

                _waiting.Enqueue(new Pending(read, batch));
            }

            SubmitWaiting();
        }

        return batch;
    }

    /// <summary>Moves waiting reads into free ring entries and hands them to the kernel. Holds <see cref="_lock"/>.</summary>
    private void SubmitWaiting()
    {
        uint tail = *_sqTail;
        int added = 0;
        while (_waiting.Count > 0 && _capacity - _freeTags.Count < _depth)
        {
            var pending = _waiting.Dequeue();
            int tag = _freeTags.Pop();
            _inFlight[tag] = pending;
            pending.Tag = tag;
            if (_ticksPerByte > 0 && pending.Done == 0)
            {
                _channelFree = Math.Max(_channelFree, Stopwatch.GetTimestamp()) + (long)(pending.Read.Length * _ticksPerByte);
                pending.Due = _channelFree + _latencyTicks;
            }

            var file = (ExpertFileHandle)pending.Read.File;
            if (_latency != null)
            {
                WriteEntry(tail, OpTimeout, -1, 0, (nint)_latency, 1, TimeoutUserData | (ulong)(uint)tag, SqeLink, TimeoutEtimeSuccess);
                tail++;
                added++;
            }

            WriteEntry(tail, OpRead, file.Descriptor, pending.Read.Offset + pending.Done, pending.Read.Destination.HostAddress + (nint)pending.Done,
                (uint)(pending.Read.Length - pending.Done), (ulong)tag);
            tail++;
            added++;
        }

        if (added == 0)
        {
            return;
        }

        Volatile.Write(ref *_sqTail, tail);
        Enter((uint)added, 0, 0);
    }

    private void WriteEntry(uint tail, byte op, int fd, long offset, nint address, uint length, ulong userData, byte flags = 0, uint opFlags = 0)
    {
        uint index = tail & _sqMask;
        byte* sqe = (byte*)_sqes + index * SqeBytes;
        new Span<byte>(sqe, SqeBytes).Clear();
        sqe[0] = op;
        sqe[1] = flags;
        *(int*)(sqe + 4) = fd;
        *(long*)(sqe + 8) = offset;
        *(long*)(sqe + 16) = address;
        *(uint*)(sqe + 24) = length;
        *(uint*)(sqe + 28) = opFlags;
        *(ulong*)(sqe + 32) = userData;
        _sqArray[index] = index;
    }

    /// <summary><c>io_uring_enter</c>, retried on EINTR.</summary>
    private long Enter(uint submit, uint minComplete, uint flags)
    {
        while (true)
        {
            long r = LinuxFileNative.Syscall(EnterSyscall, _ring, submit, minComplete, flags, 0, 0);
            if (r >= 0)
            {
                return r;
            }

            int errno = Marshal.GetLastPInvokeError();
            if (errno != Interrupted)
            {
                throw new IOException($"io_uring_enter failed: errno {errno}.");
            }
        }
    }

    private void Reap()
    {
        while (!_disposed)
        {
            try
            {
                WaitForCompletions();
            }
            catch (IOException) when (_disposed)
            {
                return;
            }

            uint head = *_cqHead;
            uint tail = Volatile.Read(ref *_cqTail);
            var finished = new List<(Pending Read, int Result)>();
            for (; head != tail; head++)
            {
                byte* cqe = _cqes + (head & _cqMask) * CqeBytes;
                ulong userData = *(ulong*)cqe;
                int result = *(int*)(cqe + 8);
                if (userData == WakeUserData || (userData & TimeoutUserData) != 0)
                {
                    // The wake-up, or the emulated latency ahead of a read (it expired: -ETIME; it failed: the read reports ECANCELED).
                    continue;
                }

                Pending pending;
                lock (_lock)
                {
                    pending = _inFlight[(int)userData]!;
                }

                if (_ticksPerByte > 0)
                {
                    _held.Enqueue((pending, result), pending.Due);
                }
                else
                {
                    finished.Add((pending, result));
                }
            }

            Volatile.Write(ref *_cqHead, head);
            while (_held.TryPeek(out var read, out long due) && due <= Stopwatch.GetTimestamp())
            {
                _held.Dequeue();
                finished.Add(read);
            }

            lock (_lock)
            {
                foreach (var (pending, result) in finished)
                {
                    _inFlight[pending.Tag] = null;
                    _freeTags.Push(pending.Tag);
                    Finish(pending, result);
                }

                if (!_disposed)
                {
                    SubmitWaiting();
                }
            }
        }
    }

    /// <summary>Waits for a completion, or until the first read the emulated bandwidth holds back is due.</summary>
    private void WaitForCompletions()
    {
        if (!_held.TryPeek(out _, out long due))
        {
            Enter(0, 1, EnterGetEvents);
            return;
        }

        long ticks = due - Stopwatch.GetTimestamp();
        if (ticks <= 0)
        {
            return;
        }

        long ns = (long)(ticks * (1e9 / Stopwatch.Frequency));
        long* timeout = stackalloc long[2];
        timeout[0] = ns / 1_000_000_000;
        timeout[1] = ns % 1_000_000_000;
        // struct io_uring_getevents_arg: sigmask, its size, padding, the timeout.
        long* argument = stackalloc long[3];
        argument[0] = 0;
        argument[1] = 0;
        argument[2] = (long)timeout;
        long r = LinuxFileNative.Syscall(EnterSyscall, _ring, 0, 1, EnterGetEvents | EnterExtArg, (long)argument, 3 * sizeof(long));
        if (r < 0 && Marshal.GetLastPInvokeError() is var errno and not TimerExpired and not Interrupted)
        {
            throw new IOException($"io_uring_enter failed: errno {errno}.");
        }
    }

    /// <summary>Completes a read, or queues its remainder after a short read that did not reach the end of the file. Holds <see cref="_lock"/>.</summary>
    private void Finish(Pending pending, int result)
    {
        if (result < 0)
        {
            pending.Batch.FailRead(new IOException($"io_uring read of '{pending.Read.File.Path}' at {pending.Read.Offset} failed: errno {-result}."
                + (result == -125 && _latency != null ? " (the emulated latency's timeout failed: it needs Linux 5.16+)" : "")));
            return;
        }

        pending.Done += result;
        bool atEnd = result == 0 || pending.Read.Offset + pending.Done >= pending.Read.File.Length;
        if (pending.Done < pending.Read.Length && !atEnd)
        {
            _waiting.Enqueue(pending);
            return;
        }

        pending.Batch.CompleteRead(pending.Done);
    }

    private nint Map(nuint bytes, long offset)
    {
        nint address = LinuxFileNative.Mmap(0, bytes, ProtReadWrite, MapSharedPopulate, _ring, offset);
        if (address == -1)
        {
            throw new IOException($"mmap of the io_uring ring failed: errno {Marshal.GetLastPInvokeError()}.");
        }

        return address;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        lock (_lock)
        {
            _disposed = true;
            // A no-op entry wakes the reaper out of its wait.
            uint tail = *_sqTail;
            WriteEntry(tail, OpNop, -1, 0, 0, 0, WakeUserData);
            Volatile.Write(ref *_sqTail, tail + 1);
            Enter(1, 0, 0);
        }

        _reaper.Join();
        LinuxFileNative.Munmap(_sqes, _sqesBytes);
        LinuxFileNative.Munmap(_cqMap, _cqMapBytes);
        LinuxFileNative.Munmap(_sqMap, _sqMapBytes);
        LinuxFileNative.Close(_ring);
        NativeMemory.Free(_latency);
    }

    /// <summary><c>struct io_uring_params</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Parameters
    {
        public uint SqEntries;
        public uint CqEntries;
        public uint Flags;
        public uint SqThreadCpu;
        public uint SqThreadIdle;
        public uint Features;
        public uint WqFd;
        public uint Reserved0;
        public uint Reserved1;
        public uint Reserved2;
        public SqRingOffsets SqOffsets;
        public CqRingOffsets CqOffsets;
    }

    /// <summary><c>struct io_sqring_offsets</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct SqRingOffsets
    {
        public uint Head;
        public uint Tail;
        public uint RingMask;
        public uint RingEntries;
        public uint Flags;
        public uint Dropped;
        public uint Array;
        public uint Reserved;
        public ulong UserAddress;
    }

    /// <summary><c>struct io_cqring_offsets</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct CqRingOffsets
    {
        public uint Head;
        public uint Tail;
        public uint RingMask;
        public uint RingEntries;
        public uint Overflow;
        public uint Cqes;
        public uint Flags;
        public uint Reserved;
        public ulong UserAddress;
    }
}
