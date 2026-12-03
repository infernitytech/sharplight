using Sharplight.Runtime;

namespace Sharplight.Models;

/// <summary>
/// The one load path of every model kind: opens the file set through the registered importers (<see cref="Importers"/>), then builds
/// the definition through the registered architectures (<see cref="Architectures"/>), or takes the prebuilt definition of an
/// <c>.slm</c> package. The one public way to open and build a model's definition (<see cref="Open"/>, <see cref="OpenHeader"/>,
/// <see cref="Build"/>); <c>TaskModel.Load</c> (and through it every task client, <c>LlmModel</c> and <c>SpanScorer</c>) and the package
/// converter load through a loader. Registered as a singleton by <c>services.AddSharplight()</c> and by every importer or architecture registration;
/// thread-safe.
/// </summary>
/// <example>
/// <code>
/// using var services = SharplightDefaults.CreateServiceProvider();   // Sharplight
/// var loader = services.GetRequiredService&lt;ModelLoader&gt;();
/// using var model = TaskModel.Load(loader, new LlmLoadOptions { ModelPath = "qwen3-4b-q4_k_m.gguf", Devices = [slot] });
/// var definition = loader.Build(loader.Open("qwen3-4b-q4_k_m.gguf"));   // the definition alone
/// </code>
/// </example>
public sealed class ModelLoader
{
    /// <summary>Creates a loader over a set of formats and architectures.</summary>
    /// <param name="importers">The model formats.</param>
    /// <param name="architectures">The model architectures.</param>
    public ModelLoader(ModelImporterCatalog importers, ArchitectureCatalog architectures)
    {
        ArgumentNullException.ThrowIfNull(importers);
        ArgumentNullException.ThrowIfNull(architectures);
        Importers = importers;
        Architectures = architectures;
    }

    /// <summary>The model formats this loader opens.</summary>
    public ModelImporterCatalog Importers { get; }

    /// <summary>The model architectures this loader builds.</summary>
    public ArchitectureCatalog Architectures { get; }

    /// <summary>
    /// Opens a primary model with the matching importer plus auxiliary sources (e.g. a vision projector under
    /// <see cref="Vision.AuxiliaryRoles.Mmproj"/>); roles the caller leaves out are filled with the companion files the primary's importer
    /// finds (<see cref="ModelImporterCatalog.FindCompanions"/>).
    /// </summary>
    /// <param name="path">The primary model file or directory.</param>
    /// <param name="auxiliary">Auxiliary files by role, or <see langword="null"/> for none.</param>
    /// <returns>The opened sources; the caller owns their resources (<see cref="Build"/> hands them to the definition). On failure
    /// everything opened so far is released.</returns>
    /// <exception cref="NotSupportedException">No registered importer can open one of the paths.</exception>
    public ModelSourceSet Open(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary = null) => Importers.OpenSet(path, auxiliary);

    /// <summary>
    /// Opens the starts of a model's files (<see cref="IModelImporter.OpenHeader"/>), e.g. of a partial download, to size it: the same as
    /// <see cref="Open"/> with the header of every file. Build or load (<c>TaskModel.Load(loader, sources, options)</c>) the result to
    /// inspect it; reading weights that are not there fails.
    /// </summary>
    /// <param name="path">The primary model file or directory, possibly incomplete.</param>
    /// <param name="auxiliary">Auxiliary files by role, or <see langword="null"/> for none.</param>
    /// <returns>The opened sources.</returns>
    /// <exception cref="NotSupportedException">No registered importer can open one of the paths.</exception>
    public ModelSourceSet OpenHeader(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary = null) => Importers.OpenHeaderSet(path, auxiliary);

    /// <summary>
    /// Builds the definition of opened sources through the registered architectures (or takes the prebuilt definition of an <c>.slm</c>
    /// package).
    /// </summary>
    /// <param name="sources">The sources to build from (<see cref="Open"/>, <see cref="OpenHeader"/>); the definition owns their resources,
    /// which are released when the build fails.</param>
    /// <param name="options">Adapter options, or <see langword="null"/> for the defaults.</param>
    /// <param name="log">Receives progress messages, or <see langword="null"/>.</param>
    /// <returns>The built definition.</returns>
    /// <exception cref="NotSupportedException">No adapter handles the architecture.</exception>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions? options = null, Action<string>? log = null)
    {
        ArgumentNullException.ThrowIfNull(sources);
        try
        {
            return Architectures.Build(sources, options, log);
        }
        catch
        {
            DisposeAll(sources);
            throw;
        }
    }

    /// <summary>Opens and builds a model, reporting the reading and building stages.</summary>
    /// <param name="path">Model file or directory.</param>
    /// <param name="auxiliary">Auxiliary files by role.</param>
    /// <param name="adapter">Adapter settings.</param>
    /// <param name="progress">Load progress receiver, or <see langword="null"/>.</param>
    /// <param name="log">Log receiver, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels between the stages.</param>
    /// <param name="transformSources">Rewrites the opened sources before the build (e.g. a lazy weight conversion), or <see langword="null"/>.</param>
    /// <param name="fragmentationCheck">Whether the files are checked for fragmentation in the background (<see cref="Tasks.TaskLoadOptions.FragmentationCheck"/>).</param>
    /// <returns>The built definition and the primary source it was built from.</returns>
    internal (ModelDefinition Definition, ModelSource Source) Load(string path, IEnumerable<KeyValuePair<string, string>> auxiliary,
        AdapterOptions adapter, IProgress<LoadProgress>? progress, Action<string>? log, CancellationToken cancellationToken,
        Func<ModelSourceSet, ModelSourceSet>? transformSources = null, bool fragmentationCheck = true)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        cancellationToken.ThrowIfCancellationRequested();
        var reading = new LoadProgressCounter(progress, LoadStage.Reading, 1, path);
        var sources = Open(path, auxiliary);
        reading.Complete();
        if (fragmentationCheck)
        {
            ModelFileFragmentation.StartCheck(path, auxiliary, log);
        }

        return Load(sources, adapter, progress, log, cancellationToken, transformSources);
    }

    /// <summary>The same as the path overload for opened sources, which it releases when it fails.</summary>
    internal (ModelDefinition Definition, ModelSource Source) Load(ModelSourceSet sources, AdapterOptions adapter, IProgress<LoadProgress>? progress,
        Action<string>? log, CancellationToken cancellationToken, Func<ModelSourceSet, ModelSourceSet>? transformSources = null)
    {
        try
        {
            if (transformSources is not null)
            {
                sources = transformSources(sources);
            }

            cancellationToken.ThrowIfCancellationRequested();
            var building = new LoadProgressCounter(progress, LoadStage.Building, 1);
            var definition = Architectures.Build(sources, adapter, log, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            building.Complete();
            return (definition, sources.Primary);
        }
        catch
        {
            DisposeAll(sources);
            throw;
        }
    }

    private static void DisposeAll(ModelSourceSet sources)
    {
        sources.Primary.DisposeResources();
        foreach (var source in sources.Auxiliary.Values)
        {
            source.DisposeResources();
        }
    }
}
