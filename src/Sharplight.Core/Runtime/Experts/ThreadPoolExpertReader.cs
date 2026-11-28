using System.Collections.Concurrent;
using System.Diagnostics;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// Reads with positional reads (<c>pread</c>) on a few dedicated threads, one read each at a time: the portable backend, and the Linux fallback
/// where io_uring is unavailable (old kernels, containers whose seccomp profile blocks it). On Linux the files are opened with <c>O_DIRECT</c>.
/// A diagnostic bandwidth limit (<see cref="ExpertReaders.ReadLimitVariable"/>) emulates a slower drive: the reads then complete no faster than
/// one channel of that bandwidth would deliver them, in the order they finish; <see cref="ExpertReaders.ReadLatencyVariable"/> adds a latency
/// to every read (a network volume), which holds the read's thread like a real one.
/// </summary>
internal sealed unsafe class ThreadPoolExpertReader : IExpertReader
{
    private readonly BlockingCollection<(ExpertRead Read, ExpertReadBatch Batch)> _queue = new();
    private readonly Thread[] _threads;
    private readonly double _ticksPerByte;
    private readonly long _latencyTicks;
    private readonly object _limitLock = new();
    /// <summary>When the emulated channel has delivered every read so far (Stopwatch ticks).</summary>
    private long _channelFree;

    /// <param name="threads">Reads in flight at most (the queue depth).</param>
    /// <param name="bytesPerSecond">The emulated drive's bandwidth, or 0 for none.</param>
    /// <param name="latencySeconds">The emulated drive's latency per read, or 0 for none.</param>
    public ThreadPoolExpertReader(int threads, double bytesPerSecond = 0, double latencySeconds = 0)
    {
        _latencyTicks = (long)(Math.Max(0, latencySeconds) * Stopwatch.Frequency);
        _ticksPerByte = bytesPerSecond > 0 ? Stopwatch.Frequency / bytesPerSecond : 0;
        _threads = new Thread[Math.Max(1, threads)];
        for (int i = 0; i < _threads.Length; i++)
        {
            _threads[i] = new Thread(Work) { IsBackground = true, Name = $"Sharplight expert reader {i}" };
            _threads[i].Start();
        }
    }

    /// <inheritdoc/>
    public string Name => $"threads x{_threads.Length}"
        + (_ticksPerByte > 0 ? $", limited to {Stopwatch.Frequency / _ticksPerByte / 1e6:0} MB/s" : "")
        + (_latencyTicks > 0 ? $", {_latencyTicks * 1e6 / Stopwatch.Frequency:0} us latency" : "");

    /// <inheritdoc/>
    public bool SupportsDeviceDestinations => false;

    /// <inheritdoc/>
    public IExpertFile Open(string path) => ExpertFileHandle.Open(path, direct: true);

    /// <inheritdoc/>
    public ExpertReadBatch Submit(ReadOnlySpan<ExpertRead> reads)
    {
        var batch = new ExpertReadBatch(reads.Length);
        foreach (var read in reads)
        {
            _queue.Add((read, batch));
        }

        return batch;
    }

    private void Work()
    {
        foreach (var (read, batch) in _queue.GetConsumingEnumerable())
        {
            try
            {
                long started = Stopwatch.GetTimestamp();
                long done = ReadFully(read);
                if (_ticksPerByte > 0 || _latencyTicks > 0)
                {
                    Throttle(started, done);
                }

                batch.CompleteRead(done);
            }
            catch (Exception e)
            {
                batch.FailRead(e);
            }
        }
    }

    /// <summary>
    /// Holds a read of <paramref name="bytes"/> started at <paramref name="started"/> until the emulated channel has delivered it and its
    /// latency has passed.
    /// </summary>
    private void Throttle(long started, long bytes)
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

        while (Stopwatch.GetTimestamp() is var now && now < due)
        {
            double ms = (due - now) * 1000.0 / Stopwatch.Frequency;
            if (ms >= 1.5)
            {
                Thread.Sleep((int)(ms - 0.5));
            }
            else
            {
                Thread.Yield();
            }
        }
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
        _queue.CompleteAdding();
        foreach (var thread in _threads)
        {
            thread.Join();
        }

        _queue.Dispose();
    }
}
