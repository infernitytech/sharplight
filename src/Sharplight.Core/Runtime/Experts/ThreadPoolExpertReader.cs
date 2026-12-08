using System.Collections.Concurrent;
using System.Diagnostics;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// Reads with positional reads (<c>pread</c>) on a few dedicated threads, one read each at a time: the portable backend, and the Linux fallback
/// where io_uring is unavailable (old kernels, containers whose seccomp profile blocks it). On Linux the files are opened with <c>O_DIRECT</c>.
/// A diagnostic bandwidth limit (<see cref="ExpertReaders.ReadLimitVariable"/>) emulates a slower drive: the reads then complete no faster than
/// one channel of that bandwidth would deliver them, in the order they finish; <see cref="ExpertReaders.ReadLatencyVariable"/> adds a latency
/// to every read (a network volume), which holds the read's thread like a real one. The emulated drive keeps its own clock: a read is due a latency
/// after it was submitted or after the previous read of its thread was due, whichever is later, not after the thread got to it, so that a loaded
/// host that wakes the threads late does not add its delays read after read (only the last of a thread's run waits on the scheduler).
/// </summary>
internal sealed unsafe class ThreadPoolExpertReader : IExpertReader
{
    private readonly BlockingCollection<(ExpertRead Read, ExpertReadBatch Batch, long Submitted)> _queue = new();
    private readonly List<Thread> _threads = [];
    private readonly double _ticksPerByte;
    private readonly long _latencyTicks;
    private readonly bool _direct;
    private readonly object _limitLock = new();
    /// <summary>When the emulated channel has delivered every read so far (Stopwatch ticks).</summary>
    private long _channelFree;

    /// <param name="threads">Reads in flight at most (the queue depth).</param>
    /// <param name="bytesPerSecond">The emulated drive's bandwidth, or 0 for none.</param>
    /// <param name="latencySeconds">The emulated drive's latency per read, or 0 for none.</param>
    /// <param name="direct">
    /// Whether to open the files with <c>O_DIRECT</c> on Linux. Tests of an emulated drive turn it off: the real drive's reads then come from the
    /// page cache and add nothing to the emulated times (a container disk that serializes direct reads at ~10 ms each made 4 reads with 20 ms
    /// of emulated latency take 40 ms, issue #2177).
    /// </param>
    public ThreadPoolExpertReader(int threads, double bytesPerSecond = 0, double latencySeconds = 0, bool direct = true)
    {
        _direct = direct;
        _latencyTicks = (long)(Math.Max(0, latencySeconds) * Stopwatch.Frequency);
        _ticksPerByte = bytesPerSecond > 0 ? Stopwatch.Frequency / bytesPerSecond : 0;
        TryWiden(Math.Max(1, threads));
    }

    /// <inheritdoc/>
    public int Depth
    {
        get
        {
            lock (_threads)
            {
                return _threads.Count;
            }
        }
    }

    /// <inheritdoc/>
    /// <remarks>Starts threads up to <paramref name="depth"/>; the reader never gets narrower.</remarks>
    public bool TryWiden(int depth)
    {
        lock (_threads)
        {
            if (_queue.IsAddingCompleted)
            {
                return false;
            }

            while (_threads.Count < depth)
            {
                var thread = new Thread(Work) { IsBackground = true, Name = $"Sharplight expert reader {_threads.Count}" };
                thread.Start();
                _threads.Add(thread);
            }

            return true;
        }
    }

    /// <inheritdoc/>
    public string Name => $"threads x{Depth}"
        + (_ticksPerByte > 0 ? $", limited to {Stopwatch.Frequency / _ticksPerByte / 1e6:0} MB/s" : "")
        + (_latencyTicks > 0 ? $", {_latencyTicks * 1e6 / Stopwatch.Frequency:0} us latency" : "");

    /// <inheritdoc/>
    public bool SupportsDeviceDestinations => false;

    /// <inheritdoc/>
    public IExpertFile Open(string path) => ExpertFileHandle.Open(path, _direct);

    /// <inheritdoc/>
    public ExpertReadBatch Submit(ReadOnlySpan<ExpertRead> reads)
    {
        var batch = new ExpertReadBatch(reads.Length);
        long submitted = Stopwatch.GetTimestamp();
        foreach (var read in reads)
        {
            _queue.Add((read, batch, submitted));
        }

        return batch;
    }

    private void Work()
    {
        // When the emulated drive finished this thread's previous read (Stopwatch ticks), on its own clock.
        long free = 0;
        // macOS: a kqueue for timers the kernel does not coalesce (MacTimerNative), only where the drive is emulated.
        int kq = OperatingSystem.IsMacOS() && (_ticksPerByte > 0 || _latencyTicks > 0) ? MacTimerNative.KQueue() : -1;
        try
        {
            foreach (var (read, batch, submitted) in _queue.GetConsumingEnumerable())
            {
                try
                {
                    long done = ReadFully(read);
                    if (_ticksPerByte > 0 || _latencyTicks > 0)
                    {
                        free = Throttle(Math.Max(submitted, free), done, kq);
                    }

                    batch.CompleteRead(done);
                }
                catch (Exception e)
                {
                    batch.FailRead(e);
                }
            }
        }
        finally
        {
            if (kq >= 0)
            {
                MacTimerNative.Close(kq);
            }
        }
    }

    /// <summary>
    /// Holds a read of <paramref name="bytes"/> that the emulated drive started at <paramref name="started"/> (its submission, or its thread's
    /// previous read's due time) until the emulated channel has delivered it and its latency has passed; returns that due time.
    /// <paramref name="kq"/> is the thread's kqueue on macOS (-1: none).
    /// </summary>
    private long Throttle(long started, long bytes, int kq)
    {
        long due = started + _latencyTicks;
        if (_ticksPerByte > 0)
        {
            lock (_limitLock)
            {
                _channelFree = Math.Max(_channelFree, started) + (long)(bytes * _ticksPerByte);
                due = Math.Max(due, _channelFree + _latencyTicks);
            }
        }

        // Sleep to the due time (a real read blocks its thread): spinning the last milliseconds of every read on 32-64 threads took the
        // cores the compute needs, and yielding on a loaded host gave the time slice away for milliseconds (docs/benchmarks.md section 156).
        // Thread.Sleep has whole milliseconds; Linux sleeps to the microsecond. macOS coalesces the sleeps of a process at utility or
        // background QoS (an agent runner, a launchd job) by up to ~150 ms, which made a 20 ms read take 45 ms or more (issue #1142); a
        // critical kqueue timer keeps to the microsecond.
        long* request = stackalloc long[2];
        while (Stopwatch.GetTimestamp() is var now && now < due)
        {
            long ticks = due - now;
            if (kq >= 0 && MacTimerNative.Sleep(kq, (long)(ticks * (1e9 / Stopwatch.Frequency))))
            {
                continue;
            }

            if (OperatingSystem.IsLinux() && Environment.Is64BitProcess)
            {
                long ns = (long)(ticks * (1e9 / Stopwatch.Frequency));
                request[0] = ns / 1_000_000_000;
                request[1] = ns % 1_000_000_000;
                LinuxFileNative.NanoSleep(request, 0);
            }
            else if (ticks * 1000 >= Stopwatch.Frequency)
            {
                Thread.Sleep((int)(ticks * 1000 / Stopwatch.Frequency));
            }
            else
            {
                Thread.Yield();
            }
        }

        return due;
    }

    /// <summary>Reads the whole range, or up to the end of the file.</summary>
    private static long ReadFully(ExpertRead read)
    {
        if (read.Destination.HostAddress == 0)
        {
            throw new NotSupportedException("The thread-pool expert reader reads into host memory only.");
        }

        var file = (ExpertFileHandle)read.File;
        long done = 0;
        while (done < read.Length)
        {
            var destination = new Span<byte>((byte*)read.Destination.HostAddress + done, (int)(read.Length - done));
            int n = RandomAccess.Read(file.Handle, destination, read.Offset + done);
            if (n <= 0)
            {
                break;
            }

            done += n;
        }

        return done;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        Thread[] threads;
        lock (_threads)
        {
            _queue.CompleteAdding();
            threads = [.. _threads];
        }

        foreach (var thread in threads)
        {
            thread.Join();
        }

        _queue.Dispose();
    }
}
