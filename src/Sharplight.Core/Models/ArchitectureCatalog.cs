using System.Diagnostics.CodeAnalysis;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Models;

/// <summary>
/// The model architectures a host supports: the <see cref="IModelAdapter"/>, <see cref="IMultimodalArchitecture"/> and
/// <see cref="AuxiliaryArchitecture"/> services registered with the container (<c>services.AddSharplightArchitectures()</c>, or
/// <c>services.AddModelAdapter&lt;T&gt;()</c> and friends). Registered as a singleton by every architecture registration; thread-safe.
/// </summary>
public sealed class ArchitectureCatalog
{
    private readonly IModelAdapter[] _adapters;
    private readonly ICompositeModelAdapter[] _composites;
    private readonly Dictionary<string, IModelAdapter> _byArchitecture = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, IMultimodalArchitecture> _multimodal = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, string> _auxiliaryOnly = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Creates the catalog.</summary>
    /// <param name="adapters">The adapters in registration order; for an architecture claimed by several, the last one wins.</param>
    /// <param name="auxiliaryOnly">Architectures that are only loaded as auxiliary sources.</param>
    /// <param name="composites">Adapters that build one model from several sources, consulted in registration order.</param>
    public ArchitectureCatalog(IEnumerable<IModelAdapter> adapters, IEnumerable<AuxiliaryArchitecture>? auxiliaryOnly = null,
        IEnumerable<ICompositeModelAdapter>? composites = null)
        : this(adapters, null, auxiliaryOnly, composites)
    {
    }

    /// <summary>Creates the catalog with the prompt assembly of image-capable architectures.</summary>
    /// <param name="adapters">The adapters in registration order; for an architecture claimed by several, the last one wins.</param>
    /// <param name="multimodal">Prompt assembly for image-capable architectures; for an architecture claimed by several, the last one wins.</param>
    /// <param name="auxiliaryOnly">Architectures that are only loaded as auxiliary sources.</param>
    /// <param name="composites">Adapters that build one model from several sources, consulted in registration order.</param>
    internal ArchitectureCatalog(IEnumerable<IModelAdapter> adapters, IEnumerable<IMultimodalArchitecture>? multimodal,
        IEnumerable<AuxiliaryArchitecture>? auxiliaryOnly, IEnumerable<ICompositeModelAdapter>? composites)
    {
        ArgumentNullException.ThrowIfNull(adapters);
        _adapters = [.. adapters.Distinct()];
        _composites = [.. (composites ?? []).Distinct()];
        foreach (var adapter in _adapters)
        {
            foreach (var architecture in adapter.Architectures)
            {
                _byArchitecture[architecture] = adapter;
            }
        }

        foreach (var handler in multimodal ?? [])
        {
            foreach (var architecture in handler.Architectures)
            {
                _multimodal[architecture] = handler;
            }
        }

        foreach (var auxiliary in auxiliaryOnly ?? [])
        {
            _auxiliaryOnly[auxiliary.Architecture] = auxiliary.Role;
        }
    }

    /// <summary>The registered adapters, each once, in registration order.</summary>
    public IReadOnlyList<IModelAdapter> Adapters => _adapters;

    /// <summary>The registered composite adapters, each once, in registration order.</summary>
    public IReadOnlyList<ICompositeModelAdapter> CompositeAdapters => _composites;

    /// <summary>
    /// Finds the adapter for a source: the one registered for its architecture, else the first adapter whose
    /// <see cref="IModelAdapter.CanLoad"/> accepts it.
    /// </summary>
    /// <param name="source">The primary source.</param>
    /// <param name="adapter">The adapter, or <see langword="null"/> when none matches.</param>
    /// <returns><see langword="true"/> when an adapter was found.</returns>
    public bool TryFindAdapter(ModelSource source, [NotNullWhen(true)] out IModelAdapter? adapter)
    {
        ArgumentNullException.ThrowIfNull(source);
        adapter = _byArchitecture.TryGetValue(source.Architecture, out var registered) && registered.CanLoad(source)
            ? registered
            : _adapters.FirstOrDefault(a => a.CanLoad(source));
        return adapter is not null;
    }

    /// <summary>Finds the multimodal prompt assembly of a canonical architecture.</summary>
    /// <param name="architecture">The canonical architecture id.</param>
    /// <param name="multimodal">The handler, or <see langword="null"/> when the architecture has no media support.</param>
    /// <returns><see langword="true"/> when a handler was found.</returns>
    internal bool TryFindMultimodal(string architecture, [NotNullWhen(true)] out IMultimodalArchitecture? multimodal)
    {
        ArgumentNullException.ThrowIfNull(architecture);
        return _multimodal.TryGetValue(architecture, out multimodal);
    }

    /// <summary>
    /// Builds the model definition for a set of sources: a prebuilt definition (saved package) is used as is unless
    /// <see cref="AdapterOptions.PackageGraphs"/> and the requested options call for a rebuild from its stored weights and metadata (see
    /// <see cref="Models.PackageGraphs"/>), otherwise the matching adapter builds it (a composite adapter that accepts the whole set first,
    /// see <see cref="ICompositeModelAdapter"/>) and the definition gets a <see cref="ModelDefinition.BuildRecord"/>. Then the graph optimization
    /// phase runs (without <see cref="AdapterOptions.DisabledGraphPasses"/>) unless the definition already carries the pipeline's id or
    /// <see cref="AdapterOptions.OptimizeGraphs"/> is false (see
    /// <see cref="GraphOptimizer.PrepareForLoad"/>).
    /// </summary>
    /// <param name="sources">The sources to build from.</param>
    /// <param name="options">Adapter options, or <see langword="null"/> for the defaults.</param>
    /// <param name="log">Receives progress messages (the optimization summary, rebuild decisions), or <see langword="null"/>.</param>
    /// <returns>The built definition; it takes over the weights of <paramref name="sources"/>.</returns>
    /// <exception cref="NotSupportedException">
    /// No adapter handles the architecture, auxiliary sources were given with an already built definition, or a package must be rebuilt (an
    /// explicitly requested KV cache type, <see cref="Models.PackageGraphs.Rebuild"/>) and cannot be.
    /// </exception>
    /// <param name="cancellationToken">Checked between the adapter's build and the graph optimization (a load's slow stages: building can
    /// transform weights, optimizing rewrites every graph).</param>
    internal ModelDefinition Build(ModelSourceSet sources, AdapterOptions? options = null, Action<string>? log = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sources);
        options ??= new AdapterOptions();
        sources = WeightPatches.Merge(sources);
        if (sources.Primary.Definition is { } prebuilt)
        {
            if (sources.Auxiliary.Count > 0)
            {
                throw new NotSupportedException($"'{sources.Primary.Path}' already contains a built model; auxiliary files ({string.Join(", ", sources.Auxiliary.Keys)}) must be added before it is saved.");
            }

            var stored = StoredOrRebuilt(prebuilt, options, log);
            cancellationToken.ThrowIfCancellationRequested();
            return KvCacheScales.Apply(GraphOptimizer.PrepareForLoad(stored, options.OptimizeGraphs, log, options.DisabledGraphPasses));
        }

        var definition = BuildRecorded(sources, WithCheckpointKvCache(sources.Primary, options, log));
        cancellationToken.ThrowIfCancellationRequested();
        return KvCacheScales.Apply(GraphOptimizer.PrepareForLoad(definition, options.OptimizeGraphs, log, options.DisabledGraphPasses));
    }

    /// <summary>
    /// The options with the KV cache type the checkpoint declares (<see cref="CanonicalKeys.KvCacheQuantization"/>: <c>fp8</c> → <c>f8e4m3</c>
    /// when its static k / v scales are 1 (<see cref="CanonicalKeys.KvCacheUnitScales"/>, vLLM's FP8 cache, #1956) or per-tensor scales are
    /// recorded (<see cref="CanonicalKeys.KvCacheKeyScales"/>, applied by <see cref="KvCacheScales"/>, #1975), else <c>f8e4m3_b32</c>; vLLM
    /// follows such a checkpoint with its FP8 cache, #1023) when the load did not ask for one (<see cref="AdapterOptions.RequireKvCacheType"/>
    /// unset); otherwise <paramref name="options"/> unchanged. A declared quantization Sharplight has no cache for is logged and left at the default.
    /// </summary>
    internal static AdapterOptions WithCheckpointKvCache(ModelSource source, AdapterOptions options, Action<string>? log)
    {
        if (source.Metadata.TryGetValue(CanonicalKeys.KvCacheQuantization, out var value) is false || value is not string declared)
        {
            return options;
        }

        if (options.RequireKvCacheType)
        {
            if (!(declared == "fp8" && (options.KvCacheType == DataType.F8E4M3_B32 || options.KvCacheType == DataType.F8E4M3)))
            {
                log?.Invoke($"KV cache: {options.KvCacheType} as requested (the checkpoint declares a {declared} KV cache).");
            }

            return options;
        }

        if (declared != "fp8")
        {
            log?.Invoke($"KV cache: {options.KvCacheType} (the checkpoint declares a {declared} KV cache, which Sharplight has no form of).");
            return options;
        }

        if (source.Metadata.TryGetValue(CanonicalKeys.KvCacheUnitScales, out var unit) && unit is true)
        {
            log?.Invoke($"KV cache: {DataType.F8E4M3} (the checkpoint declares an FP8 KV cache with unit k / v scales: E4M3 codes of the values, as vLLM "
                + "stores them). Set the KV cache type (e.g. --kv-type f8e4m3_b32 or f16) to override.");
            return options.ForLoad(DataType.F8E4M3, requireKvCacheType: false, options.ContextLength, options.RecurrentStateType, options.ConvWindowType);
        }

        if (source.Metadata.ContainsKey(CanonicalKeys.KvCacheKeyScales) || source.Metadata.ContainsKey(CanonicalKeys.KvCacheValueScales))
        {
            log?.Invoke($"KV cache: {DataType.F8E4M3} (the checkpoint declares an FP8 KV cache with calibrated per-tensor k / v scales: E4M3 codes of "
                + "the values divided by them, as vLLM stores them). Set the KV cache type (e.g. --kv-type f8e4m3_b32 or f16) to override.");
            return options.ForLoad(DataType.F8E4M3, requireKvCacheType: false, options.ContextLength, options.RecurrentStateType, options.ConvWindowType);
        }

        log?.Invoke($"KV cache: {DataType.F8E4M3_B32} (the checkpoint declares an FP8 KV cache whose k / v scales are not per-tensor, or a package "
            + "built before #1975 that did not record them; the cache scales every 32 values). Set the KV cache type (e.g. --kv-type f16) to override.");
        return options.ForLoad(DataType.F8E4M3_B32, requireKvCacheType: false, options.ContextLength, options.RecurrentStateType, options.ConvWindowType);
    }

    /// <summary>
    /// Rebuilds a stored (package) definition with the registered adapters from its stored weights and canonical metadata, as recorded in
    /// its <see cref="ModelDefinition.BuildRecord"/> (a package without one is rebuilt from its primary source alone). The adapter options
    /// are the recorded ones; <paramref name="options"/> overrides the KV cache type when <see cref="AdapterOptions.RequireKvCacheType"/> is
    /// set, the context length when it is positive, and the dimensions, pooling and normalization when given. The result owns the stored
    /// definition's resources and carries a new build record; the graph optimization phase has not run on it.
    /// </summary>
    /// <param name="stored">The stored definition (e.g. <c>ModelSource.Definition</c> of an opened package).</param>
    /// <param name="options">Overrides, or <see langword="null"/> for the recorded options.</param>
    /// <returns>The rebuilt definition.</returns>
    /// <exception cref="NotSupportedException">
    /// The definition cannot be rebuilt: it was built from format-specific data packages do not store (an ONNX graph), no adapter builds
    /// its architecture, the adapter needs a source weight the package does not keep, or the rebuild lacks graphs the stored definition has.
    /// </exception>
    internal ModelDefinition Rebuild(ModelDefinition stored, AdapterOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(stored);
        options ??= new AdapterOptions();
        var record = stored.BuildRecord;
        if (record is { NotRebuildableReason: { } reason })
        {
            throw new NotSupportedException($"'{stored.Name}' cannot be rebuilt: {reason}.");
        }

        var buildOptions = RebuildOptions(stored, options);
        ModelDefinition rebuilt;
        try
        {
            rebuilt = BuildRecorded(BuildRecording.Sources(stored), buildOptions);
        }
        catch (Exception e) when (e is not OperationCanceledException and not OutOfMemoryException)
        {
            string missing = record?.Sources.SelectMany(s => s.MissingWeights).Take(8).ToList() is { Count: > 0 } names
                ? $" (source weights the package does not keep: {string.Join(", ", names)})" : "";
            string legacy = record is null ? " The package has no build record (it was written before Sharplight stored one), so only its primary source was rebuilt." : "";
            throw new NotSupportedException($"'{stored.Name}' cannot be rebuilt from its stored weights and metadata: {e.Message}{missing}.{legacy}", e);
        }

        var lost = stored.Graphs.Keys.Where(g => !rebuilt.Graphs.ContainsKey(g)).Order(StringComparer.Ordinal).ToList();
        if (lost.Count > 0)
        {
            Dispose(rebuilt.OwnedResources);
            throw new NotSupportedException($"'{stored.Name}' cannot be rebuilt: the rebuild lacks the stored graph(s) {string.Join(", ", lost)}"
                + (record is null ? " (the package has no build record: it was written before Sharplight stored one, and was probably converted with auxiliary sources such as a vision projector)." : "."));
        }

        return BuildRecording.Copy(rebuilt, [.. stored.OwnedResources, .. rebuilt.OwnedResources], rebuilt.BuildRecord);
    }

    /// <summary>Builds and records a definition from sources without a prebuilt definition; the optimization phase has not run.</summary>
    private ModelDefinition BuildRecorded(ModelSourceSet sources, AdapterOptions options)
    {
        if (sources.Auxiliary.Count > 0 && _composites.FirstOrDefault(c => c.CanLoad(sources)) is { } composite)
        {
            return BuildRecording.Record(composite.Build(sources, options, this), sources, options);
        }

        if (!TryFindAdapter(sources.Primary, out var adapter))
        {
            if (_composites.Select(c => c.DescribeMissingSources(sources)).FirstOrDefault(m => m is not null) is { } missing)
            {
                throw new NotSupportedException(missing);
            }

            throw NoAdapter(sources.Primary);
        }

        return BuildRecording.Record(adapter.Build(sources, options), sources, options);
    }

    /// <summary>The stored definition, or its rebuild when <see cref="AdapterOptions.PackageGraphs"/> and the requested options call for one.</summary>
    private ModelDefinition StoredOrRebuilt(ModelDefinition stored, AdapterOptions options, Action<string>? log)
    {
        var required = new List<string>();
        if (options.RequireKvCacheType && StoredKvCacheType(stored) is { } kv && kv != options.KvCacheType && KvCachesChange(stored, options.KvCacheType))
        {
            if (options.KvCacheType == DataType.F16 && options.PackageGraphs == PackageGraphs.Auto)
            {
                // f16 is what every front end sends by default: a package built with a smaller cache keeps it.
                log?.Invoke($"Package graphs: keeping the package's {kv} KV caches (it was built with them); load with PackageGraphs.Rebuild or run "
                    + "'sharplight-convert rebuild --kv-type f16' for f16 caches.");
            }
            else
            {
                required.Add($"KV cache type {options.KvCacheType} (stored: {kv})");
            }
        }

        if (stored.Property(WellKnown.GraphContextThreshold, 0) is > 0 and var threshold)
        {
            int context = options.ContextLength > 0 ? options.ContextLength : stored.Property(WellKnown.ContextLength, 0);
            bool builtLong = stored.Property(WellKnown.GraphLongContext, false);
            if (context > 0 && context > threshold != builtLong)
            {
                required.Add($"context {context} (the stored graphs are built for contexts {(builtLong ? "above" : "up to")} {threshold})");
            }
        }

        var record = stored.BuildRecord;
        bool outdated = record is not null && record.BuilderRevision < ModelBuildRecord.CurrentBuilderRevision;
        switch (options.PackageGraphs)
        {
            case PackageGraphs.Stored:
                if (required.Count > 0)
                {
                    log?.Invoke($"Package graphs: using the stored graphs as requested (PackageGraphs.Stored); not honoured: {string.Join("; ", required)}.");
                }

                return stored;
            case PackageGraphs.Rebuild:
                return Rebuilt(stored, options, log, "requested");
            default:
                if (required.Count > 0)
                {
                    try
                    {
                        return Rebuilt(stored, options, log, string.Join("; ", required));
                    }
                    catch (NotSupportedException e)
                    {
                        throw new NotSupportedException($"The package's stored graphs cannot honour {string.Join("; ", required)}, and {e.Message} "
                            + "Load it with PackageGraphs.Stored to use the stored graphs as they are, or convert the model again from its source.", e);
                    }
                }

                if (outdated && record!.IsRebuildable)
                {
                    try
                    {
                        return Rebuilt(stored, options, log, $"built by builder revision {record.BuilderRevision} ({record.EngineVersion}), current {ModelBuildRecord.CurrentBuilderRevision}");
                    }
                    catch (NotSupportedException e)
                    {
                        log?.Invoke($"Package graphs: using the stored graphs of builder revision {record.BuilderRevision}: {e.Message}");
                    }
                }

                return stored;
        }
    }

    private ModelDefinition Rebuilt(ModelDefinition stored, AdapterOptions options, Action<string>? log, string why)
    {
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        var rebuilt = Rebuild(stored, options);
        log?.Invoke($"Package graphs: rebuilt {rebuilt.Graphs.Count} graph(s) of {stored.Name} from the stored weights and metadata ({why}) [{stopwatch.ElapsedMilliseconds} ms]");
        return rebuilt;
    }

    /// <summary>The recorded options, overridden by what <paramref name="options"/> asks for (see <see cref="Rebuild"/>).</summary>
    private static AdapterOptions RebuildOptions(ModelDefinition stored, AdapterOptions options)
    {
        var record = stored.BuildRecord;
        var recorded = record?.ToAdapterOptions() ?? new AdapterOptions
        {
            KvCacheType = StoredKvCacheType(stored) ?? DataType.F16,
            RecurrentStateType = options.RecurrentStateType,
            ConvWindowType = options.ConvWindowType,
        };
        return new AdapterOptions
        {
            KvCacheType = options.RequireKvCacheType ? options.KvCacheType : recorded.KvCacheType,
            ContextLength = options.ContextLength > 0 ? options.ContextLength : recorded.ContextLength,
            RecurrentStateType = recorded.RecurrentStateType,
            ConvWindowType = recorded.ConvWindowType,
            IncludeAuxiliaryGraphs = recorded.IncludeAuxiliaryGraphs,
            EmbeddingPooling = options.EmbeddingPooling ?? recorded.EmbeddingPooling,
            EmbeddingNormalize = options.EmbeddingNormalize ?? recorded.EmbeddingNormalize,
            Dimensions = options.Dimensions.Count > 0 ? options.Dimensions : recorded.Dimensions,
            OptimizeGraphs = options.OptimizeGraphs,
            DisabledGraphPasses = options.DisabledGraphPasses,
        };
    }

    /// <summary>
    /// The KV cache type a stored definition was built with: the recorded one, else the most common type of its KV cache states (null
    /// without any).
    /// </summary>
    private static DataType? StoredKvCacheType(ModelDefinition stored)
    {
        var caches = stored.States.Where(st => st.Kind is StateKind.KeyCache or StateKind.ValueCache).ToList();
        if (caches.Count == 0)
        {
            return null;
        }

        return stored.BuildRecord?.KvCacheType ?? caches.GroupBy(st => st.Type).OrderByDescending(g => g.Count()).First().Key;
    }

    /// <summary>
    /// Whether a KV cache of the stored definition would get another type with <paramref name="requested"/> (rows that are not whole blocks of
    /// a block-quantized type stay f16, see <see cref="AdapterOptions.KvRowType"/>).
    /// </summary>
    private static bool KvCachesChange(ModelDefinition stored, DataType requested)
        => stored.States.Any(st => st.Kind is StateKind.KeyCache or StateKind.ValueCache && st.Shape.Rank > 0
            && st.Type != (st.Shape[-1].IsSymbolic ? requested : AdapterOptions.KvRowType(requested, st.Shape[-1].Fixed)));

    private static void Dispose(IEnumerable<IDisposable> resources)
    {
        foreach (var resource in resources)
        {
            resource.Dispose();
        }
    }

    private NotSupportedException NoAdapter(ModelSource source)
    {
        if (_auxiliaryOnly.TryGetValue(source.Architecture, out var role))
        {
            return new NotSupportedException($"'{source.Path}' is a {role} model (architecture '{source.Architecture}'), not a model of its own: load it as the "
                + $"'{role}' auxiliary source of the model it was made for.");
        }

        if (_adapters.Length == 0)
        {
            return new NotSupportedException($"No adapter for architecture '{source.Architecture}': no architecture adapters are registered. Register them "
                + "with services.AddSharplight() (Sharplight) or services.AddSharplightArchitectures() (Sharplight.Core).");
        }

        return new NotSupportedException($"No adapter for architecture '{source.Architecture}'. Registered: {string.Join(", ", _byArchitecture.Keys)}");
    }
}
