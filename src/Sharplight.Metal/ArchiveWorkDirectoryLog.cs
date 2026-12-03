namespace Sharplight.Metal;

/// <summary>What became of the Metal work directories of one device's written archives (<see cref="GpuArchiverWorkDirectories"/>, #1072). Thread-safe.</summary>
internal sealed class ArchiveWorkDirectoryLog
{
    private readonly Lock _lock = new();
    private readonly List<string> _deleted = [];
    private int _unattributed;
    private int _undeleted;

    /// <summary>The work directories found and deleted.</summary>
    public IReadOnlyList<string> Deleted
    {
        get
        {
            lock (_lock)
            {
                return [.. _deleted];
            }
        }
    }

    /// <summary>Archives whose work directory could not be told apart from another process's (left to Metal / disk-guard).</summary>
    public int Unattributed => Volatile.Read(ref _unattributed);

    /// <summary>Work directories found that could not be deleted.</summary>
    public int Undeleted => Volatile.Read(ref _undeleted);

    internal void OnDeleted(string directory)
    {
        lock (_lock)
        {
            _deleted.Add(directory);
        }
    }

    internal void OnUnattributed() => Interlocked.Increment(ref _unattributed);

    internal void OnUndeleted() => Interlocked.Increment(ref _undeleted);
}
