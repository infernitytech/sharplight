using System.Diagnostics;

namespace Sharplight.Metal;

/// <summary>
/// Decides when the device's binary archive is written to the artifact store (#655), with the pacing the Vulkan pipeline cache saver
/// arrived at (#552): serializing costs time in proportion to every pipeline the archive holds, so it is not done in each compile. The
/// first save after new pipelines starts at once on a pool thread, later ones at least <see cref="MinInterval"/> apart (and
/// <see cref="MaxDutyFactor"/> times the last save's duration), and the last one when the device is disposed. A killed process
/// therefore loses the pipelines of about one interval. Thread-safe.
/// </summary>
internal sealed class ArchiveSaveSchedule : IDisposable
{
    /// <summary>Shortest time between the end of a save and the start of the next.</summary>
    public static readonly TimeSpan MinInterval = TimeSpan.FromSeconds(10);

    /// <summary>A save that took t is followed by at least this many t without one.</summary>
    public const int MaxDutyFactor = 20;

    private readonly Func<bool> _pending;
    private readonly Action _save;
    private readonly TimeSpan _minInterval;
    /// <summary>Guards the schedule; never held during a save.</summary>
    private readonly Lock _lock = new();
    /// <summary>Held during a save.</summary>
    private readonly Lock _saveLock = new();
    private readonly Timer _timer;
    /// <summary>A save is wanted: the timer is armed, or the running save arms it when it ends.</summary>
    private bool _scheduled;
    private bool _running;
    private bool _closed;
    private long _nextSave;

    /// <summary>Creates the schedule.</summary>
    /// <param name="pending">Whether there is anything to save (cheap; called under the schedule's lock).</param>
    /// <param name="save">Saves what is pending; must not throw.</param>
    /// <param name="minInterval">Shortest time between saves, or <see langword="null"/> for <see cref="MinInterval"/>.</param>
    public ArchiveSaveSchedule(Func<bool> pending, Action save, TimeSpan? minInterval = null)
    {
        _pending = pending;
        _save = save;
        _minInterval = minInterval ?? MinInterval;
        _timer = new Timer(_ => Run());
    }

    /// <summary>Schedules a save when something is pending. Does not block.</summary>
    public void Request()
    {
        lock (_lock)
        {
            if (_closed || _scheduled || !_pending())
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

    /// <summary>Saves what is pending now, waiting for a save that is running (tests, diagnostics); the schedule stays as it is.</summary>
    public void Flush()
    {
        lock (_saveLock)
        {
            bool closed;
            lock (_lock)
            {
                closed = _closed;
            }

            if (!closed && _pending())
            {
                _save();
            }
        }
    }

    /// <summary>Saves what is pending, waiting for a save that is running; nothing is saved afterwards.</summary>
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
            if (_pending())
            {
                _save();
            }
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

                // Pipelines recorded from here on need another request.
                _scheduled = false;
                _running = true;
            }

            long start = Stopwatch.GetTimestamp();
            _save();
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
}
