namespace Sharplight.Studio.Services.Threading;

/// <summary>
/// Runs a refresh one at a time: the runtime raises its change events from engine threads, and a dispatcher that runs inline off the
/// UI thread would otherwise edit a collection while another refresh enumerates it. A refresh requested from inside a refresh (a
/// handler of the collection or of a property reaching the runtime) runs after the current one, because editing the collection while
/// its change notifications are being delivered is what throws "Collection was modified".
/// </summary>
internal sealed class SerializedRefresh
{
    private readonly Action _refresh;
    private readonly object _lock = new();
    private bool _running;
    private bool _again;

    /// <param name="refresh">The refresh itself; never runs concurrently with itself.</param>
    public SerializedRefresh(Action refresh)
    {
        _refresh = refresh;
    }

    /// <summary>True while a refresh runs.</summary>
    public bool IsRunning => _running;

    /// <summary>Runs the refresh, or, when called from inside one, runs it again once the current one returns.</summary>
    public void Run()
    {
        lock (_lock)
        {
            if (_running)
            {
                _again = true;
                return;
            }

            _running = true;
            try
            {
                do
                {
                    _again = false;
                    _refresh();
                }
                while (_again);
            }
            finally
            {
                _running = false;
            }
        }
    }
}
