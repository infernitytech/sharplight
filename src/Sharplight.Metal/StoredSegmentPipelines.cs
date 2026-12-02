using Sharplight.Metal.Interop;

namespace Sharplight.Metal;

/// <summary>
/// The artifact store's archive of one compiled segment's pipelines (#683, <see cref="MetalDevice.StoredSegmentKey"/>) during the
/// creation of its pipelines: looked up first, and when a pipeline created for the segment was missing from it, rewritten with all of them
/// (<see cref="TakeFunctions"/>). Opening one archive per segment instead of one per pipeline saves Metal's fixed cost of opening an
/// archive (~3 ms of wall time each on an M6, contended across threads). Thread-safe.
/// </summary>
internal sealed class StoredSegmentPipelines : IDisposable
{
    private readonly Lock _lock = new();
    private readonly List<(nint Library, nint Function)> _functions = [];
    private bool _missed;
    private bool _taken;

    /// <summary>Creates the lookup of the entry <paramref name="key"/>.</summary>
    /// <param name="key">The entry's key in the store.</param>
    /// <param name="archive">The stored archive, or null when there is none (or Metal refused it).</param>
    public StoredSegmentPipelines(string key, MetalBinaryArchive? archive)
    {
        Key = key;
        Archive = archive;
    }

    /// <summary>The entry's key in the store.</summary>
    public string Key { get; }

    /// <summary>The stored archive, or null.</summary>
    public MetalBinaryArchive? Archive { get; }

    /// <summary>Notes a pipeline created for the segment; takes over one reference of each handle.</summary>
    /// <param name="library">The retained library of <paramref name="function"/>.</param>
    /// <param name="function">The retained kernel function.</param>
    /// <param name="missing">Whether the pipeline is missing from <see cref="Archive"/> and worth storing there (it was compiled, or found in an entry of its own).</param>
    public void Add(nint library, nint function, bool missing)
    {
        lock (_lock)
        {
            if (!_taken)
            {
                _functions.Add((library, function));
                _missed |= missing;
                return;
            }
        }

        Foundation.Release(function);
        Foundation.Release(library);
    }

    /// <summary>
    /// The functions to write into the entry when a pipeline was not in the stored archive (the caller takes them over), else null; later
    /// <see cref="Add"/>s release their handles.
    /// </summary>
    public (nint Library, nint Function)[]? TakeFunctions()
    {
        lock (_lock)
        {
            _taken = true;
            if (!_missed)
            {
                return null;
            }

            (nint Library, nint Function)[] functions = [.. _functions];
            _functions.Clear();
            return functions;
        }
    }

    /// <summary>Releases the archive and the functions not taken.</summary>
    public void Dispose()
    {
        List<(nint Library, nint Function)> functions;
        lock (_lock)
        {
            _taken = true;
            functions = [.. _functions];
            _functions.Clear();
        }

        foreach (var (library, function) in functions)
        {
            Foundation.Release(function);
            Foundation.Release(library);
        }

        Archive?.Dispose();
    }
}
