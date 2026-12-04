using System.Collections.Concurrent;

namespace Sharplight.Native;

/// <summary>
/// Collects the <see cref="IProgress{T}"/> reports of a client that reports on any thread (3D generation, #1488), so that the calling thread
/// passes them to the host: <see cref="Drain"/> runs until the work ends.
/// </summary>
internal sealed class ProgressQueue : IProgress<double>, IDisposable
{
    private readonly BlockingCollection<double> _values = [];

    public void Report(double value)
    {
        try
        {
            _values.Add(value);
        }
        catch (Exception error) when (error is InvalidOperationException or ObjectDisposedException)
        {
            // Reported after the work ended.
        }
    }

    /// <summary>Passes the reports to <paramref name="send"/> on the calling thread until <paramref name="work"/> ends; returns its result.</summary>
    public T Drain<T>(Task<T> work, Action<double> send)
    {
        work.ContinueWith(_ => _values.CompleteAdding(), CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        foreach (var value in _values.GetConsumingEnumerable())
        {
            send(value);
        }

        return work.GetAwaiter().GetResult();
    }

    public void Dispose() => _values.Dispose();
}
