namespace Sharplight.Native;

/// <summary>
/// Counts what uses an engine's devices (calls that may open or query them, loaded models), and closes the devices when the last user is
/// gone after an unload asked for it: an idle engine then holds no device (driver contexts, pipelines, memory pools). Users wait while
/// the devices close. Thread-safe.
/// </summary>
/// <param name="close">Closes every opened device; called with no user.</param>
internal sealed class DeviceUse(Action close)
{
    private readonly object _lock = new();
    private int _users;
    private bool _closeWhenIdle;
    private bool _closing;

    /// <summary>Starts a use; waits while the devices are closing.</summary>
    public void Enter()
    {
        lock (_lock)
        {
            while (_closing)
            {
                Monitor.Wait(_lock);
            }

            _users++;
        }
    }

    /// <summary>Ends a use; with <paramref name="closeDevices"/> the devices close once nothing uses them.</summary>
    public void Exit(bool closeDevices = false)
    {
        lock (_lock)
        {
            _users--;
            _closeWhenIdle |= closeDevices;
            if (_users > 0 || !_closeWhenIdle)
            {
                return;
            }

            _closeWhenIdle = false;
            _closing = true;
        }

        try
        {
            close();
        }
        finally
        {
            lock (_lock)
            {
                _closing = false;
                Monitor.PulseAll(_lock);
            }
        }
    }

    /// <summary>Runs <paramref name="call"/> as a use.</summary>
    public T Run<T>(Func<T> call)
    {
        Enter();
        try
        {
            return call();
        }
        finally
        {
            Exit();
        }
    }
}
