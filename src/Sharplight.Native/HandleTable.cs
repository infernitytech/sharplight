namespace Sharplight.Native;

/// <summary>
/// The objects of one kind by handle. Handles are numbers, never reused (also across kinds, <see cref="NativeHandles"/>), so a stale or
/// foreign handle is refused instead of reaching freed memory. A call holds its object (<see cref="Use{TResult}"/>), and
/// <see cref="Remove"/> waits for such calls. Thread-safe.
/// </summary>
/// <param name="kind">The handle's name in messages ("engine", "model", ...).</param>
internal sealed class HandleTable<T>(string kind)
    where T : class
{
    private readonly Dictionary<nint, Entry> _entries = [];
    private readonly object _lock = new();

    public nint Add(T value)
    {
        nint handle = NativeHandles.Next();
        lock (_lock)
        {
            _entries.Add(handle, new Entry(value));
        }

        return handle;
    }

    /// <summary>Runs <paramref name="call"/> with the object of <paramref name="handle"/>.</summary>
    public void Use(nint handle, Action<T> call) => Use(handle, value =>
    {
        call(value);
        return true;
    });

    /// <summary>Runs <paramref name="call"/> with the object of <paramref name="handle"/>.</summary>
    public TResult Use<TResult>(nint handle, Func<T, TResult> call)
    {
        Entry? entry;
        lock (_lock)
        {
            entry = Find(handle);
            entry.Calls++;
        }

        try
        {
            return call(entry.Value);
        }
        finally
        {
            lock (_lock)
            {
                entry.Calls--;
                Monitor.PulseAll(_lock);
            }
        }
    }

    /// <summary>
    /// Takes the object out after the calls using it have ended; the caller disposes it. <paramref name="closing"/> runs first, outside the
    /// lock, while new calls are refused, e.g. to cancel what the running calls wait for.
    /// </summary>
    public T Remove(nint handle, Action<T>? closing = null)
    {
        Entry entry;
        lock (_lock)
        {
            entry = Find(handle);
            entry.Closing = true;
        }

        closing?.Invoke(entry.Value);
        lock (_lock)
        {
            while (entry.Calls > 0)
            {
                Monitor.Wait(_lock);
            }

            _entries.Remove(handle);
            return entry.Value;
        }
    }

    /// <summary>The object of <paramref name="handle"/> if it is one of this table (no call is held), else null.</summary>
    public T? TryGet(nint handle)
    {
        lock (_lock)
        {
            return _entries.TryGetValue(handle, out var entry) && !entry.Closing ? entry.Value : null;
        }
    }

    private Entry Find(nint handle)
    {
        if (!_entries.TryGetValue(handle, out var entry))
        {
            throw NativeApiException.InvalidArgument(handle == 0 ? $"The {kind} is NULL." : $"The {kind} handle is not valid (destroyed?).");
        }

        return entry.Closing ? throw new NativeApiException(NativeStatus.InvalidState, $"The {kind} is being destroyed.") : entry;
    }

    private sealed class Entry(T value)
    {
        public T Value { get; } = value;

        public int Calls { get; set; }

        public bool Closing { get; set; }
    }
}
