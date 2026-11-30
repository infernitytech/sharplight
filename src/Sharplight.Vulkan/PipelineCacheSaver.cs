using System.Diagnostics;

namespace Sharplight.Vulkan;

/// <summary>
/// Decides when the driver pipeline cache is written to the artifact store. Getting the blob, hashing and writing it costs time in
/// proportion to every pipeline it ever held (about 310 ms for 247 MB), so it is not done in each compile (#552): the first save
/// after new pipelines starts at once on a pool thread, later ones at least <see cref="MinInterval"/> apart (and
/// <see cref="MaxDutyFactor"/> times the last save's duration, for slow drivers), and the last one when the device is disposed. A killed
/// process therefore loses the pipelines of about one interval. Nothing is written when the blob did not grow, and once it passed the
/// size cap it is never serialized again. Thread-safe.
/// </summary>
internal sealed class PipelineCacheSaver : IDisposable
{
    /// <summary>Shortest time between the end of a save and the start of the next.</summary>
    public static readonly TimeSpan MinInterval = TimeSpan.FromSeconds(10);

    /// <summary>A save that took t is followed by at least this many t without one.</summary>
    public const int MaxDutyFactor = 20;

    private readonly Func<long> _size;
    private readonly Func<byte[]?> _read;
    private readonly Action<byte[]> _write;
    private readonly Action _discard;
    private readonly long _maxBytes;
    private readonly TimeSpan _minInterval;
    /// <summary>Guards the schedule; never held during a save.</summary>
    private readonly Lock _lock = new();
    /// <summary>Held during a save.</summary>
    private readonly Lock _saveLock = new();
    private readonly Timer _timer;
    private int _added;
    private volatile int _savedAdded;
    private long _storedBytes;
    /// <summary>A save is wanted: the timer is armed, or the running save arms it when it ends.</summary>
    private bool _scheduled;
    private bool _running;
    private bool _closed;
    private volatile bool _full;
    private long _nextSave;

    /// <summary>Creates the saver of one driver pipeline cache.</summary>
    /// <param name="size">Size of the blob in bytes, or -1 when the driver does not tell.</param>
    /// <param name="read">The blob, or <see langword="null"/> when the driver does not give it.</param>
    /// <param name="write">Stores the blob.</param>
    /// <param name="discard">Removes the stored blob.</param>
    /// <param name="maxBytes">Largest blob that is stored; past it the stored blob is removed, so that the next process rebuilds it.</param>
    /// <param name="storedBytes">Size of the blob that is in the store already, -1 for none.</param>
    /// <param name="minInterval">Shortest time between saves, or <see langword="null"/> for <see cref="MinInterval"/>.</param>
    public PipelineCacheSaver(Func<long> size, Func<byte[]?> read, Action<byte[]> write, Action discard, long maxBytes, long storedBytes, TimeSpan? minInterval = null)
    {
        _size = size;
        _read = read;
        _write = write;
        _discard = discard;
        _maxBytes = maxBytes;
        _storedBytes = storedBytes;
        _minInterval = minInterval ?? MinInterval;
        _timer = new Timer(_ => Run());
    }

    /// <summary>Saves that wrote the blob.</summary>
    public int Saves => Volatile.Read(ref _saves);

    private int _saves;

    /// <summary>A pipeline was created in the cache.</summary>
    public void PipelineAdded() => Interlocked.Increment(ref _added);

    /// <summary>Schedules a save when pipelines were added since the last one. Does not block.</summary>
    public void Request()
    {
        lock (_lock)
        {
            if (_closed || _full || _scheduled || Volatile.Read(ref _added) == _savedAdded)
            {
                return;
            }

            _scheduled = true;
            if (!_running)
            {
                Arm();
            }
        }
    }

    private void Arm()
    {
        var wait = _nextSave == 0 ? TimeSpan.Zero : Stopwatch.GetElapsedTime(Stopwatch.GetTimestamp(), _nextSave);
        _timer.Change(wait < TimeSpan.Zero ? TimeSpan.Zero : wait, Timeout.InfiniteTimeSpan);
    }

    /// <summary>Saves what is pending, waiting for a save that is running; nothing is read from the driver afterwards.</summary>
    public void Dispose()
    {
        lock (_lock)
        {
            if (_closed)
            {
                return;
            }

            _closed = true;
        }

        _timer.Dispose();
        lock (_saveLock)
        {
            Save();
        }
    }

    private void Run()
    {
        lock (_saveLock)
        {
            lock (_lock)
            {
                if (_closed)
                {
                    return;
                }

                // Pipelines added from here on need another request.
                _scheduled = false;
                _running = true;
            }

            long start = Stopwatch.GetTimestamp();
            Save();
            long end = Stopwatch.GetTimestamp();
            lock (_lock)
            {
                long minimum = (long)(_minInterval.TotalSeconds * Stopwatch.Frequency);
                _nextSave = end + Math.Max(minimum, MaxDutyFactor * (end - start));
                _running = false;
                if (_scheduled && !_closed)
                {
                    // Requested during this save, when the interval after it was not known yet.
                    Arm();
                }
            }
        }
    }

    private void Save()
    {
        int added = Volatile.Read(ref _added);
        if (_full || added == _savedAdded)
        {
            return;
        }

        try
        {
            long bytes = _size();
            if (bytes < 0)
            {
                return;
            }

            if (bytes > _maxBytes)
            {
                // Too large to keep: reset, so the next process rebuilds the cache from the pipelines it uses.
                _full = true;
                _discard();
                return;
            }

            if (bytes != _storedBytes)
            {
                var data = _read();
                if (data is null || data.Length > _maxBytes)
                {
                    // Not given now, or grown past the cap meanwhile: the next save sees it.
                    return;
                }

                _write(data);
                _storedBytes = data.Length;
                Interlocked.Increment(ref _saves);
            }

            _savedAdded = added;
        }
        catch (Exception)
        {
            // The store is only an accelerator, and this runs on a pool thread or during disposal.
        }
    }
}
