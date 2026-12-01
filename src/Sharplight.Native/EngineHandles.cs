namespace Sharplight.Native;

/// <summary>
/// The engines by handle. Handles are numbers, never reused, so a stale handle is refused instead of reaching freed memory. A call holds
/// its engine (<see cref="Use"/>), and <see cref="Remove"/> waits for such calls. Thread-safe.
/// </summary>
internal static class EngineHandles
{
    private static readonly Dictionary<nint, Entry> s_entries = [];
    private static readonly object s_lock = new();
    private static nint s_next;

    public static nint Add(NativeEngine engine)
    {
        lock (s_lock)
        {
            // Multiples of 16 look like aligned pointers to the host's tools.
            nint handle = ++s_next * 16;
            s_entries.Add(handle, new Entry(engine));
            return handle;
        }
    }

    /// <summary>Runs <paramref name="call"/> with the engine of <paramref name="handle"/>.</summary>
    public static void Use(nint handle, Action<NativeEngine> call)
    {
        Entry? entry;
        lock (s_lock)
        {
            entry = Find(handle);
            entry.Calls++;
        }

        try
        {
            call(entry.Engine);
        }
        finally
        {
            lock (s_lock)
            {
                entry.Calls--;
                Monitor.PulseAll(s_lock);
            }
        }
    }

    /// <summary>Takes the engine out after the calls using it have ended; the caller disposes it.</summary>
    public static NativeEngine Remove(nint handle)
    {
        lock (s_lock)
        {
            var entry = Find(handle);
            entry.Closing = true;
            while (entry.Calls > 0)
            {
                Monitor.Wait(s_lock);
            }

            s_entries.Remove(handle);
            return entry.Engine;
        }
    }

    private static Entry Find(nint handle)
    {
        if (!s_entries.TryGetValue(handle, out var entry))
        {
            throw NativeApiException.InvalidArgument(handle == 0 ? "The engine is NULL." : "The engine handle is not valid (destroyed?).");
        }

        return entry.Closing ? throw new NativeApiException(NativeStatus.InvalidState, "The engine is being destroyed.") : entry;
    }

    private sealed class Entry(NativeEngine engine)
    {
        public NativeEngine Engine { get; } = engine;

        public int Calls { get; set; }

        public bool Closing { get; set; }
    }
}
