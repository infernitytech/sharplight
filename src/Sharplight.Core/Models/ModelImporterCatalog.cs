using System.Diagnostics.CodeAnalysis;

namespace Sharplight.Models;

/// <summary>
/// The model formats a host supports: the <see cref="IModelImporter"/> services registered with the container
/// (<c>services.AddSharplightImporters()</c>, <c>services.AddGgufImporter()</c>, ... or <c>services.AddModelImporter&lt;T&gt;()</c>).
/// Registered as a singleton by every importer registration; thread-safe. Opening a model goes through <see cref="ModelLoader.Open"/>.
/// </summary>
public sealed class ModelImporterCatalog
{
    private readonly IModelImporter[] _importers;

    /// <summary>Creates the catalog over a set of importers.</summary>
    /// <param name="importers">The importers in registration order; of several with the same <see cref="IModelImporter.Format"/> the last one wins.</param>
    public ModelImporterCatalog(IEnumerable<IModelImporter> importers)
    {
        ArgumentNullException.ThrowIfNull(importers);
        var all = importers.ToList();
        _importers = [.. all.Where((importer, index) => all.FindLastIndex(other => string.Equals(other.Format, importer.Format, StringComparison.OrdinalIgnoreCase)) == index)];
    }

    /// <summary>The importers, in the order they are tried.</summary>
    public IReadOnlyList<IModelImporter> Importers => _importers;

    /// <summary>
    /// Finds the importer with the highest <see cref="IModelImporter.Priority"/> whose <see cref="IModelImporter.CanOpen"/> accepts
    /// <paramref name="path"/> (ties: by format name). A format that shares a container with another (a diffusion checkpoint in a GGUF or
    /// safetensors file) claims its files by checking their content and ranking above the generic importer.
    /// </summary>
    /// <param name="path">File or directory.</param>
    /// <param name="importer">The importer, or <see langword="null"/> when none accepts the path.</param>
    /// <returns><see langword="true"/> when an importer was found.</returns>
    public bool TryFind(string path, [NotNullWhen(true)] out IModelImporter? importer)
    {
        ArgumentNullException.ThrowIfNull(path);
        importer = _importers.OrderByDescending(i => i.Priority).ThenBy(i => i.Format, StringComparer.Ordinal).FirstOrDefault(i => i.CanOpen(path));
        return importer is not null;
    }

    /// <summary>
    /// Inspects a model before opening it (<see cref="IModelImporter.Inspect"/>): a path goes to the importer that opens it (<see cref="TryFind"/>), an
    /// architecture name to the importer of its <see cref="ModelInspectionSource.Format"/>, and files read before a download (or a path no importer
    /// opens yet, e.g. a checkpoint folder whose weights are still downloading) to the importers in <see cref="TryFind"/> order until one recognizes them.
    /// </summary>
    /// <param name="source">What to inspect.</param>
    /// <returns>The inspection, or <see langword="null"/> when no registered importer recognizes the source.</returns>
    public ModelInspection? Inspect(ModelInspectionSource source)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (source.Path is { } path && TryFind(path, out var opener))
        {
            return opener.Inspect(source);
        }

        var candidates = _importers.OrderByDescending(i => i.Priority).ThenBy(i => i.Format, StringComparer.Ordinal);
        if (source.Format is { } format)
        {
            return candidates.FirstOrDefault(i => string.Equals(i.Format, ModelFormats.Normalize(format), StringComparison.OrdinalIgnoreCase))?.Inspect(source);
        }

        foreach (var importer in candidates)
        {
            if (importer.Inspect(source) is { } inspection)
            {
                return inspection;
            }
        }

        return null;
    }

    /// <summary>Inspects the model file or folder at <paramref name="path"/> (<see cref="Inspect(ModelInspectionSource)"/>).</summary>
    /// <param name="path">File or directory.</param>
    /// <returns>The inspection, or <see langword="null"/> when no registered importer recognizes the path.</returns>
    public ModelInspection? Inspect(string path) => Inspect(ModelInspectionSource.FromPath(path));

    /// <summary>Opens a model file or directory with the matching importer.</summary>
    /// <param name="path">File or directory to open.</param>
    /// <returns>The canonical source; the caller owns its resources (<see cref="ModelSource.OwnedResources"/>).</returns>
    /// <exception cref="NotSupportedException">No registered importer can open the path.</exception>
    internal ModelSource Open(string path) => Find(path).Open(path);

    /// <summary>Opens the start of a model file with the matching importer (<see cref="IModelImporter.OpenHeader"/>), to size the model.</summary>
    /// <param name="path">File or directory, possibly incomplete.</param>
    /// <returns>The canonical source; the caller owns its resources (<see cref="ModelSource.OwnedResources"/>).</returns>
    /// <exception cref="NotSupportedException">No registered importer can open the path.</exception>
    internal ModelSource OpenHeader(string path) => Find(path).OpenHeader(path);

    private IModelImporter Find(string path)
    {
        if (!TryFind(path, out var importer))
        {
            string formats = _importers.Length == 0
                ? "(none; register importers with services.AddSharplight(), services.AddSharplightImporters() or services.AddGgufImporter() and friends)"
                : string.Join(", ", _importers.Select(i => i.Format));
            string? hint = WellKnownModelFormats.MissingRegistration(path, _importers.Select(i => i.Format));
            throw new NotSupportedException(hint is null
                ? $"No registered importer can open '{path}'. Registered formats: {formats}"
                : $"No registered importer can open '{path}': {hint} Registered formats: {formats}");
        }

        return importer;
    }

    /// <summary>
    /// The companion files the importer of <paramref name="path"/> finds next to it, by auxiliary role
    /// (<see cref="IModelImporter.FindCompanions"/>); empty when no importer opens the path or the model needs none.
    /// </summary>
    /// <param name="path">The primary model file or directory.</param>
    public IReadOnlyDictionary<string, string> FindCompanions(string path)
        => TryFind(path, out var importer) ? importer.FindCompanions(path) : new Dictionary<string, string>();

    /// <summary>
    /// The separate models that belong to the model at <paramref name="path"/>, by role (<see cref="IModelImporter.FindPairedModels"/>); empty when no importer
    /// opens the path or there are none.
    /// </summary>
    /// <param name="path">The primary model file or directory.</param>
    public IReadOnlyDictionary<string, string> FindPairedModels(string path)
        => TryFind(path, out var importer) ? importer.FindPairedModels(path) : new Dictionary<string, string>();

    /// <summary>
    /// The companion files the model at <paramref name="path"/> needs (<see cref="IModelImporter.DescribeCompanions"/>); empty when no
    /// importer opens the path or the model needs none.
    /// </summary>
    /// <param name="path">The primary model file or directory.</param>
    public IReadOnlyList<CompanionFile> DescribeCompanions(string path)
        => TryFind(path, out var importer) ? importer.DescribeCompanions(path) : [];

    /// <summary>
    /// Opens a primary model plus auxiliary sources (e.g. a vision projector under <see cref="Vision.AuxiliaryRoles.Mmproj"/>); roles the
    /// caller leaves out are filled with the companion files the primary's importer finds (<see cref="FindCompanions"/>).
    /// </summary>
    /// <param name="path">The primary model file or directory.</param>
    /// <param name="auxiliary">Auxiliary files by role, or <see langword="null"/> for none.</param>
    /// <returns>The opened sources; on failure everything opened so far is released.</returns>
    /// <exception cref="NotSupportedException">No registered importer can open one of the paths.</exception>
    internal ModelSourceSet OpenSet(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary = null) => OpenSet(path, auxiliary, Open);

    /// <summary>The same as <see cref="OpenSet(string, IEnumerable{KeyValuePair{string, string}}?)"/> with <see cref="OpenHeader"/> for every file.</summary>
    /// <param name="path">The primary model file or directory, possibly incomplete.</param>
    /// <param name="auxiliary">Auxiliary files by role, or <see langword="null"/> for none.</param>
    /// <returns>The opened sources; on failure everything opened so far is released.</returns>
    /// <exception cref="NotSupportedException">No registered importer can open one of the paths.</exception>
    internal ModelSourceSet OpenHeaderSet(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary = null) => OpenSet(path, auxiliary, OpenHeader);

    private ModelSourceSet OpenSet(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary, Func<string, ModelSource> open)
    {
        var primary = open(path);
        var opened = new Dictionary<string, ModelSource>();
        var roles = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (role, auxiliaryPath) in auxiliary ?? [])
        {
            roles[role] = auxiliaryPath;
        }

        foreach (var (role, companion) in FindCompanions(path))
        {
            roles.TryAdd(role, companion);
        }

        try
        {
            foreach (var (role, auxiliaryPath) in roles)
            {
                opened[role] = open(auxiliaryPath);
            }
        }
        catch
        {
            primary.DisposeResources();
            foreach (var source in opened.Values)
            {
                source.DisposeResources();
            }

            throw;
        }

        return new ModelSourceSet { Primary = primary, Auxiliary = opened };
    }
}
