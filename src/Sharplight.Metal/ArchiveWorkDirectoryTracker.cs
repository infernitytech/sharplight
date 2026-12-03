namespace Sharplight.Metal;

/// <summary>
/// Finds the Metal work directory of one binary archive (<see cref="GpuArchiverWorkDirectories"/>, #1072): watches the folder across every
/// add to the archive and its serialization, and claims a directory only when it is certainly the archive's own.
/// </summary>
/// <remarks>
/// Metal creates exactly one directory per archive pipelines are added to (in the first add that compiles, or in the serialization when every
/// pipeline came from its compiler cache), and the folder is shared with other processes (all bundle-less programs, all <c>dotnet x.dll</c>
/// programs). So every new entry that appears during one of the archive's operations is collected (the operations of all archives of this
/// process are serialized by <see cref="GpuArchiverWorkDirectories.Gate"/>, so only other processes can add entries meanwhile), and at
/// <see cref="Finish"/> the archive owns a directory only if it was serialized successfully and exactly one new entry was seen in all its
/// operations. Two or more means at least one belongs to another process's live archive, whose serialization would fail without it ("cannot
/// open .../PersistentState"): nothing is deleted. An archive that was never serialized (nothing added, cancelled, a failed serialization)
/// deletes nothing either, since its only candidate may be another process's. Such leftovers are counted as unattributed;
/// <c>tools/infra/disk-guard.sh</c> removes them on the fleet's Mac. Not thread-safe (like adding to an archive).
/// </remarks>
internal sealed class ArchiveWorkDirectoryTracker
{
    private readonly string? _folder;
    private readonly Func<IReadOnlySet<string>>? _list;
    private readonly Func<string, bool> _delete;
    private readonly HashSet<string> _seen = new(StringComparer.Ordinal);
    private bool _serialized;

    /// <summary>A tracker of the entries of <paramref name="folder"/>.</summary>
    /// <param name="folder">Metal's work folder, or null when it is unknown (nothing is tracked).</param>
    /// <param name="list">The folder's <c>gpuarchiver-*</c> entry names; returns the same instance while the folder did not change.</param>
    /// <param name="delete">Deletes a directory; whether it is gone.</param>
    public ArchiveWorkDirectoryTracker(string? folder, Func<IReadOnlySet<string>> list, Func<string, bool> delete)
    {
        _folder = folder;
        _list = folder is null ? null : list;
        _delete = delete;
    }

    /// <summary>A tracker of this process's work folder.</summary>
    public static ArchiveWorkDirectoryTracker ForProcess()
    {
        string? folder = GpuArchiverWorkDirectories.Folder;
        return new ArchiveWorkDirectoryTracker(folder, () => GpuArchiverWorkDirectories.Listing(folder!), GpuArchiverWorkDirectories.Delete);
    }

    /// <summary>The new entries seen in the archive's operations so far.</summary>
    public IReadOnlyCollection<string> Seen => _seen;

    /// <summary>The directory the archive certainly owns (see the remarks), or null.</summary>
    public string? Owned => _serialized && _seen.Count == 1 ? Path.Combine(_folder!, _seen.First()) : null;

    /// <summary>Runs an add to the archive, collecting the entries that appear meanwhile (also when it throws).</summary>
    public void Add(Action operation) => Observe(operation, serialization: false);

    /// <summary>Runs the archive's serialization, collecting the entries that appear meanwhile; a run that does not throw counts as serialized.</summary>
    public void Serialize(Action operation) => Observe(operation, serialization: true);

    /// <summary>
    /// Deletes the directory the archive owns, if any, and notes the outcome in <paramref name="log"/>; candidates it does not certainly own
    /// are left and counted as unattributed. Call once the archive is released.
    /// </summary>
    public void Finish(ArchiveWorkDirectoryLog? log)
    {
        if (Owned is { } directory)
        {
            if (_delete(directory))
            {
                log?.OnDeleted(directory);
            }
            else
            {
                log?.OnUndeleted();
            }
        }
        else if (_seen.Count > 0)
        {
            log?.OnUnattributed();
        }

        _seen.Clear();
        _serialized = false;
    }

    private void Observe(Action operation, bool serialization)
    {
        if (_list is null)
        {
            operation();
            return;
        }

        lock (GpuArchiverWorkDirectories.Gate)
        {
            var before = _list();
            try
            {
                operation();
                if (serialization)
                {
                    _serialized = true;
                }
            }
            finally
            {
                var after = _list();
                if (!ReferenceEquals(after, before))
                {
                    foreach (string name in after)
                    {
                        if (!before.Contains(name))
                        {
                            _seen.Add(name);
                        }
                    }
                }
            }
        }
    }
}
