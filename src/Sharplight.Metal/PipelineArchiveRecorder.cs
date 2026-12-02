using Sharplight.Runtime;

namespace Sharplight.Metal;

/// <summary>
/// Collects pipelines a device compiled itself (from MSL or a metallib, not found in any binary archive) and writes them into binary
/// archives in the artifact store (#655, #683), so that the next process, a new build of the host program included, takes their GPU code
/// from there instead of compiling it again or relying on macOS's own Metal cache. Each entry is a small archive of its own: the
/// pipelines of one compiled segment (<see cref="MetalDevice.StoredSegmentKey"/>) or a single pipeline
/// (<see cref="MetalDevice.StoredPipelineKey"/>).
/// </summary>
/// <remarks>
/// <para>
/// Small archives with keys of their own, like the per-kernel entries Vulkan and CUDA keep: a load opens only the archives of what it
/// uses, a save writes only new entries (no read-modify-write of a shared archive, so concurrent processes cannot lose each other's
/// pipelines), and the store's least-recently-used eviction drops entries no model uses any more. The single shared archive of #655
/// grew with every model and test suite run on the device (169 MiB, ~4400 pipelines on the Mac mini), and Metal's cost of opening and
/// extending an archive grows with all it holds: opening it took 5-34 s, a save of 21 pipelines a minute at 6-10 GB of memory, each
/// leaving ~2 GB of work files under macOS's <c>com.apple.gpuarchiver</c> cache folder.
/// </para>
/// <para>
/// The recorded functions (and their libraries) stay retained until they are saved or <see cref="Dispose"/> runs. <see cref="Record(string, nint, nint)"/>
/// is thread-safe; <see cref="Save"/> and <see cref="Dispose"/> must not run concurrently with each other (the
/// <see cref="ArchiveSaveSchedule"/> serializes them).
/// </para>
/// </remarks>
internal sealed class PipelineArchiveRecorder : IDisposable
{
    private readonly ICompilationCache _store;
    private readonly Func<IPipelineArchive> _createEmpty;
    private readonly Action<nint> _release;
    private readonly Lock _lock = new();
    /// <summary>Recorded entries not saved yet, by store key (the first recording of a key wins).</summary>
    private readonly Dictionary<string, (nint Library, nint Function)[]> _pending = new(StringComparer.Ordinal);
    private bool _disposed;
    private int _saves;
    private int _stored;

    /// <summary>Creates the recorder of one device's pipeline entries.</summary>
    /// <param name="store">The device's binary-tier set in the artifact store.</param>
    /// <param name="createEmpty">Creates an empty archive.</param>
    /// <param name="release">Releases a retained function or library handle.</param>
    public PipelineArchiveRecorder(ICompilationCache store, Func<IPipelineArchive> createEmpty, Action<nint> release)
    {
        _store = store;
        _createEmpty = createEmpty;
        _release = release;
    }

    /// <summary>Saves that wrote at least one pipeline.</summary>
    public int Saves => Volatile.Read(ref _saves);

    /// <summary>Entries written into the store.</summary>
    public int Stored => Volatile.Read(ref _stored);

    /// <summary>Whether pipelines were recorded since the last save.</summary>
    public bool HasPending
    {
        get
        {
            lock (_lock)
            {
                return !_disposed && _pending.Count > 0;
            }
        }
    }

    /// <summary>Records a single pipeline's function; the recorder takes over one reference of each handle (released once it is saved, or by <see cref="Dispose"/>).</summary>
    /// <param name="key">The pipeline's key in the store (<see cref="MetalDevice.StoredPipelineKey"/>).</param>
    /// <param name="library">The retained library of <paramref name="function"/>.</param>
    /// <param name="function">The retained kernel function.</param>
    public void Record(string key, nint library, nint function) => Record(key, [(library, function)]);

    /// <summary>Records the functions of one archive entry; the recorder takes over one reference of each handle (released once it is saved, or by <see cref="Dispose"/>).</summary>
    /// <param name="key">The entry's key in the store.</param>
    /// <param name="functions">The retained kernel functions and their libraries.</param>
    public void Record(string key, (nint Library, nint Function)[] functions)
    {
        lock (_lock)
        {
            if (!_disposed && functions.Length > 0 && _pending.TryAdd(key, functions))
            {
                return;
            }
        }

        ReleaseAll(functions);
    }

    private void ReleaseAll((nint Library, nint Function)[] functions)
    {
        foreach (var (library, function) in functions)
        {
            _release(function);
            _release(library);
        }
    }

    /// <summary>Writes each entry recorded since the last save into an archive of its own in the store. Never throws: the store is only an accelerator.</summary>
    public void Save()
    {
        KeyValuePair<string, (nint Library, nint Function)[]>[] pending;
        lock (_lock)
        {
            if (_disposed || _pending.Count == 0)
            {
                return;
            }

            pending = [.. _pending];
        }

        int written = 0;
        foreach (var (key, functions) in pending)
        {
            bool done;
            try
            {
                using var archive = _createEmpty();
                int added = 0;
                foreach (var (_, function) in functions)
                {
                    try
                    {
                        archive.Add(function);
                        added++;
                    }
                    catch (InvalidOperationException)
                    {
                        // One pipeline Metal does not archive must not keep the others out.
                    }
                }

                if (added == 0)
                {
                    throw new InvalidOperationException("No pipeline could be archived.");
                }

                _store.Put(key, archive.Serialize());
                written++;
                done = true;
            }
            catch (InvalidOperationException)
            {
                // An entry Metal does not archive is dropped (its pipelines compile again next time); the others are still written.
                done = true;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // An unwritable store (disk full): keep the rest for the next save.
                done = false;
            }

            if (!done)
            {
                break;
            }

            lock (_lock)
            {
                _pending.Remove(key);
            }

            ReleaseAll(functions);
        }

        if (written > 0)
        {
            Interlocked.Add(ref _stored, written);
            Interlocked.Increment(ref _saves);
        }
    }

    /// <summary>Releases the recorded functions not saved yet (call <see cref="Save"/> first to keep them).</summary>
    public void Dispose()
    {
        List<(nint Library, nint Function)[]> entries;
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            entries = [.. _pending.Values];
            _pending.Clear();
        }

        foreach (var functions in entries)
        {
            ReleaseAll(functions);
        }
    }
}
