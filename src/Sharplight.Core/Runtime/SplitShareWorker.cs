using System.Runtime.ExceptionServices;

namespace Sharplight.Runtime;

/// <summary>
/// A dedicated thread that runs the GPU share of a split expert pass (<see cref="CompiledModel"/>) while the calling thread runs the CPU
/// share, for GPU shares that wait for the disk before their copies start (experts on disk: the share's <c>Acquire</c> runs on the thread
/// that executes it). One share at a time; not on the thread pool, whose threads the CPU share's work and other hosts' work may tie up.
/// </summary>
internal sealed class SplitShareWorker : IDisposable
{
    private readonly Thread _thread;
    private readonly SemaphoreSlim _start = new(0);
    private readonly SemaphoreSlim _done = new(0);
    private Action? _work;
    private ExceptionDispatchInfo? _error;
    private bool _running;
    private volatile bool _disposed;

    public SplitShareWorker()
    {
        _thread = new Thread(Loop) { IsBackground = true, Name = "Sharplight split share" };
        _thread.Start();
    }

    /// <summary>Starts <paramref name="work"/> on the worker; <see cref="Wait"/> must follow before the next start.</summary>
    public void Start(Action work)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_running)
        {
            throw new InvalidOperationException("The split share worker is still running a share.");
        }

        _work = work;
        _error = null;
        _running = true;
        _start.Release();
    }

    /// <summary>Waits for the share <see cref="Start"/> began and rethrows its exception. Does nothing when no share runs.</summary>
    public void Wait()
    {
        if (!_running)
        {
            return;
        }

        _done.Wait();
        _running = false;
        _error?.Throw();
    }

    private void Loop()
    {
        while (true)
        {
            _start.Wait();
            if (_disposed)
            {
                return;
            }

            try
            {
                _work!();
            }
            catch (Exception e)
            {
                _error = ExceptionDispatchInfo.Capture(e);
            }
            finally
            {
                _work = null;
                _done.Release();
            }
        }
    }

    /// <summary>Waits for a running share and ends the thread.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (_running)
        {
            _done.Wait();
            _running = false;
        }

        _disposed = true;
        _start.Release();
        _thread.Join();
        _start.Dispose();
        _done.Dispose();
    }
}
