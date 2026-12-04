using System.Collections.Concurrent;

namespace Sharplight.Native;

/// <summary>Queues the reports of a client's progress (on whatever thread it reports) for the calling thread to pass on (#1489).</summary>
internal sealed class QueuedProgress(BlockingCollection<double> reports) : IProgress<double>
{
    private readonly Lock _lock = new();
    private bool _completed;

    public void Report(double value)
    {
        lock (_lock)
        {
            if (!_completed)
            {
                reports.Add(value);
            }
        }
    }

    /// <summary>Ends the queue: the reader's loop ends once it has read the queued reports; later reports are dropped.</summary>
    public void Complete()
    {
        lock (_lock)
        {
            _completed = true;
            reports.CompleteAdding();
        }
    }
}
