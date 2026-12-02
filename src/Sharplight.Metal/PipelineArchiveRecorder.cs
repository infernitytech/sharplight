using System.Security.Cryptography;
using Sharplight.Runtime;

namespace Sharplight.Metal;

/// <summary>
/// Collects the pipelines a device compiled itself (from MSL or a metallib, not found in any binary archive) and writes them into the
/// device's binary archive in the artifact store (#655), so that the next process, a new build of the host program included, takes
/// their GPU code from there instead of compiling it again or relying on macOS's own Metal cache.
/// </summary>
/// <remarks>
/// <para>
/// Each <see cref="Save"/> merges rather than replaces: it reads the stored archive, and when it is not the one this recorder wrote last
/// (another process or device stored its pipelines meanwhile, or nothing was written yet) it continues from that archive and adds every
/// pipeline recorded so far; otherwise only the ones recorded since. A stored archive that Metal refuses (damaged, or written by another
/// GPU or OS build under the same key) is counted in <see cref="Rejected"/> and deleted, and the recorder starts from an empty archive.
/// An archive grown past the size cap is deleted from the store and nothing more is written by this recorder (the next process starts
/// over with the pipelines it uses).
/// </para>
/// <para>
/// The recorded functions (and their libraries) stay retained until <see cref="Dispose"/>, so a merge into another process's archive can
/// add them again. <see cref="Record"/> is thread-safe; <see cref="Save"/> and <see cref="Dispose"/> must not run concurrently with each
/// other (the <see cref="ArchiveSaveSchedule"/> serializes them).
/// </para>
/// </remarks>
internal sealed class PipelineArchiveRecorder : IDisposable
{
    private readonly ICompilationCache _store;
    private readonly string _key;
    private readonly Func<ReadOnlyMemory<byte>, IPipelineArchive?> _load;
    private readonly Func<IPipelineArchive> _createEmpty;
    private readonly Action _remove;
    private readonly Action<nint> _release;
    private readonly long _maxBytes;
    private readonly Lock _lock = new();
    private readonly List<(nint Library, nint Function)> _functions = [];
    /// <summary>Functions of <see cref="_functions"/> stored by the last successful save.</summary>
    private int _saved;
    /// <summary>The archive being extended (null before the first save or after a reset), and how many of the functions it holds.</summary>
    private IPipelineArchive? _archive;
    private int _added;
    /// <summary>Hash of the bytes this recorder wrote last; a stored archive with another hash was written by someone else.</summary>
    private byte[]? _written;
    private bool _full;
    private bool _disposed;
    private int _saves;
    private int _rejected;

    /// <summary>Creates the recorder of one device's archive entry.</summary>
    /// <param name="store">The device's binary-tier set in the artifact store.</param>
    /// <param name="key">The archive's key in <paramref name="store"/>.</param>
    /// <param name="load">Opens stored archive bytes; null when they are refused.</param>
    /// <param name="createEmpty">Creates an empty archive.</param>
    /// <param name="remove">Deletes the stored archive.</param>
    /// <param name="release">Releases a retained function or library handle.</param>
    /// <param name="maxBytes">Largest archive that is stored.</param>
    public PipelineArchiveRecorder(ICompilationCache store, string key, Func<ReadOnlyMemory<byte>, IPipelineArchive?> load, Func<IPipelineArchive> createEmpty,
        Action remove, Action<nint> release, long maxBytes)
    {
        _store = store;
        _key = key;
        _load = load;
        _createEmpty = createEmpty;
        _remove = remove;
        _release = release;
        _maxBytes = maxBytes;
    }

    /// <summary>Saves that wrote the archive.</summary>
    public int Saves => Volatile.Read(ref _saves);

    /// <summary>Stored archives that were refused and deleted.</summary>
    public int Rejected => Volatile.Read(ref _rejected);

    /// <summary>Whether pipelines were recorded since the last save (and the archive has not outgrown the cap).</summary>
    public bool HasPending
    {
        get
        {
            lock (_lock)
            {
                return !_full && !_disposed && _functions.Count > _saved;
            }
        }
    }

    /// <summary>Records a pipeline's function; the recorder takes over one reference of each handle (released by <see cref="Dispose"/>).</summary>
    /// <param name="library">The retained library of <paramref name="function"/>.</param>
    /// <param name="function">The retained kernel function.</param>
    public void Record(nint library, nint function)
    {
        lock (_lock)
        {
            if (!_disposed && !_full)
            {
                _functions.Add((library, function));
                return;
            }
        }

        _release(function);
        _release(library);
    }

    /// <summary>Merges the pipelines recorded since the last save into the stored archive. Never throws: the store is only an accelerator.</summary>
    public void Save()
    {
        (nint Library, nint Function)[] functions;
        lock (_lock)
        {
            if (_full || _disposed || _functions.Count == _saved)
            {
                return;
            }

            functions = [.. _functions];
        }

        try
        {
            byte[]? stored = _store.TryGet(_key, out var data) && !data.IsEmpty ? SHA256.HashData(data.Span) : null;
            if (_archive is null || stored is null || _written is null || !stored.AsSpan().SequenceEqual(_written))
            {
                // Start from what is stored now (nothing, another process's archive or a damaged one) and add everything recorded.
                _archive?.Dispose();
                _archive = null;
                _added = 0;
                if (stored is not null)
                {
                    _archive = _load(data);
                    if (_archive is null)
                    {
                        Interlocked.Increment(ref _rejected);
                        _remove();
                    }
                }

                _archive ??= _createEmpty();
            }

            for (; _added < functions.Length; _added++)
            {
                try
                {
                    _archive.Add(functions[_added].Function);
                }
                catch (InvalidOperationException)
                {
                    // One pipeline Metal does not archive must not keep the others out.
                }
            }

            var bytes = _archive.Serialize();
            if (bytes.Length > _maxBytes)
            {
                lock (_lock)
                {
                    _full = true;
                }

                _archive.Dispose();
                _archive = null;
                _remove();
                return;
            }

            _store.Put(_key, bytes);
            _written = SHA256.HashData(bytes);
            lock (_lock)
            {
                _saved = functions.Length;
            }

            Interlocked.Increment(ref _saves);
        }
        catch (Exception)
        {
            // A failed save leaves the store as it was; the next request tries again from what is stored then.
            _archive?.Dispose();
            _archive = null;
        }
    }

    /// <summary>Releases the recorded functions and the archive being extended (call <see cref="Save"/> first to keep them).</summary>
    public void Dispose()
    {
        List<(nint Library, nint Function)> functions;
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            functions = [.. _functions];
            _functions.Clear();
        }

        _archive?.Dispose();
        _archive = null;
        foreach (var (library, function) in functions)
        {
            _release(function);
            _release(library);
        }
    }
}
