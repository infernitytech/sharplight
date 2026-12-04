namespace Sharplight.Models;

/// <summary>
/// The resources (memory maps, opened checkpoints) an importer opens while it builds a <see cref="ModelSource"/>: disposed together when the import
/// fails, handed to <see cref="ModelSource.OwnedResources"/> by <see cref="Complete"/> when it succeeds (#1533). Use it with <c>using</c>:
/// <code>
/// using var scope = new ImporterScope();
/// var file = scope.Own(SafetensorsFile.Open(path));
/// ...
/// return new ModelSource { ..., OwnedResources = scope.Complete() };
/// </code>
/// </summary>
internal sealed class ImporterScope : IDisposable
{
    private readonly List<IDisposable> _owned;
    private bool _completed;

    /// <summary>Creates an empty scope.</summary>
    public ImporterScope()
    {
        _owned = [];
    }

    /// <summary>Creates a scope that already owns <paramref name="resources"/> (for example those of a source being extended).</summary>
    /// <param name="resources">The resources to own.</param>
    public ImporterScope(IEnumerable<IDisposable> resources)
    {
        _owned = [.. resources];
    }

    /// <summary>The owned resources, in the order they were added (for helpers that add to a list).</summary>
    public List<IDisposable> Resources => _owned;

    /// <summary>Takes ownership of <paramref name="resource"/>.</summary>
    /// <typeparam name="T">The resource type.</typeparam>
    /// <param name="resource">The resource.</param>
    /// <returns><paramref name="resource"/>.</returns>
    public T Own<T>(T resource)
        where T : IDisposable
    {
        _owned.Add(resource);
        return resource;
    }

    /// <summary>Hands the resources to the caller (the built <see cref="ModelSource"/>); disposing the scope afterwards does nothing.</summary>
    /// <returns>The owned resources.</returns>
    public IReadOnlyList<IDisposable> Complete()
    {
        _completed = true;
        return _owned;
    }

    /// <summary>Disposes the owned resources unless <see cref="Complete"/> was called.</summary>
    public void Dispose()
    {
        if (_completed)
        {
            return;
        }

        _completed = true;
        foreach (var resource in _owned)
        {
            resource.Dispose();
        }
    }
}
