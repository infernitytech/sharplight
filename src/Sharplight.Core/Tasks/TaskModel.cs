using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tokenizers;

namespace Sharplight.Tasks;

/// <summary>
/// A loaded model of any kind: its definition (built by the registered importer and architecture adapter, or read prebuilt from an
/// <c>.slm</c> package), its <see cref="ModelDescription"/> (kind and components), and the helpers task clients use to compile
/// component graphs and build component tokenizers onto the configured devices. Task clients (<c>ITextGenerator</c>,
/// <c>ISpeechRecognizer</c>, <c>ISpeechSynthesizer</c>, <c>IImageGenerator</c>, ...) are created from it by a
/// <see cref="TaskClientProvider"/>, or resolved from the service container (<c>services.AddSpeechRecognizer(...)</c>).
/// <para>
/// The model owns the weight memory: dispose it after every client created from it. Compiling and creating clients is thread-safe;
/// the clients are not unless they say so.
/// </para>
/// </summary>
/// <example>
/// <code>
/// using var services = SharplightDefaults.CreateServiceProvider();   // Sharplight
/// var loader = services.GetRequiredService&lt;ModelLoader&gt;();
/// using var model = TaskModel.Load(loader, new TaskLoadOptions { ModelPath = "whisper-small.slm", Devices = [slot] });
/// using var recognizer = services.GetRequiredService&lt;TaskClientProvider&gt;().Create&lt;ISpeechRecognizer&gt;(model);
/// var transcription = await recognizer.TranscribeAsync(WavFile.Read("talk.wav"));
/// </code>
/// </example>
public sealed class TaskModel : IDisposable
{
    private const string ActivationRangeKeyPrefix = "activation-range|";
    private readonly ConcurrentDictionary<string, Lazy<ModelDefinition>> _variants = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, Lazy<ActivationPrecision>> _activationPrecisions = new(StringComparer.Ordinal);
    private readonly LinkedCancellation _cancellation;
    private bool _disposed;

    internal TaskModel(ModelDefinition definition, ModelSource source, TaskLoadOptions options, ArchitectureCatalog architectures)
        : this(definition, source, options, architectures, LinkedCancellation.Of(CancellationToken.None, CancellationToken.None), new LoadStatisticsRecorder(options.Progress))
    {
    }

    private TaskModel(ModelDefinition definition, ModelSource source, TaskLoadOptions options, ArchitectureCatalog architectures,
        LinkedCancellation cancellation, LoadStatisticsRecorder statistics)
    {
        _cancellation = cancellation;
        Statistics = statistics;
        Architectures = architectures;
        Definition = definition;
        Source = source;
        Options = options;
        Description = ModelDescription.Resolve(definition);
        Artifacts = options.Artifacts ?? new CompilationArtifacts(source.Artifacts);
        _diskExperts = new Lazy<Runtime.Experts.ExpertStore?>(() => Runtime.Experts.ExpertStore.ForLoad(options));
    }

    /// <summary>The built model: architecture, weights, attachments, properties and the graphs of all components.</summary>
    public ModelDefinition Definition { get; }

    /// <summary>The canonical source the definition was built from (what a saved package stores).</summary>
    public ModelSource Source { get; }

    /// <summary>The model's kind and components (the resolved default for models that do not describe themselves).</summary>
    public ModelDescription Description { get; }

    /// <summary>The architectures the model was built with (for task clients that need architecture services such as prompt assembly).</summary>
    public ArchitectureCatalog Architectures { get; }

    /// <summary>
    /// Cancels the model's compilations (<see cref="Compile"/>, <see cref="CompileComponent"/>): the model's lifetime token,
    /// the token given to <see cref="Load(ModelLoader, TaskLoadOptions, CancellationToken)"/>. Task clients that do long
    /// work of their own outside compilation may observe it too.
    /// </summary>
    public CancellationToken CancellationToken => _cancellation.Token;

    /// <summary>
    /// How the model was loaded and compiled so far: time per load stage, and per device the kernels compiled or taken from caches, the
    /// pipelines created or taken from stored device code and the stored device code rejected. Every later compilation of the model
    /// (clients, components, <c>LlmModel</c> views) adds to it.
    /// </summary>
    public ModelLoadStatistics LoadStatistics => Statistics.Snapshot(Artifacts);

    /// <summary>The recorder of <see cref="LoadStatistics"/>, the progress receiver of the model's loads and compilations.</summary>
    internal LoadStatisticsRecorder Statistics { get; }

    /// <summary>The options the model was loaded with; also used for every compilation.</summary>
    public TaskLoadOptions Options { get; }

    /// <summary>The pool the model's clients rent their <see cref="PooledBuffer{T}"/> results from: <see cref="TaskLoadOptions.BufferPool"/> or <see cref="Sharplight.BufferPool.Shared"/>.</summary>
    public BufferPool BufferPool => Options.BufferPool ?? BufferPool.Shared;

    /// <summary>
    /// The precompiled-artifact routing every compilation of this model consults and records into. <see cref="CompilationArtifacts.Export"/>
    /// gives the artifact sets recorded so far, e.g. to store with <c>PackageTools.AddArtifacts</c> so later loads skip kernel compilation.
    /// </summary>
    public CompilationArtifacts Artifacts { get; }

    /// <summary>Weight buffers shared by all graphs compiled from this model, so components that share weights upload them once per device.</summary>
    internal SharedWeights SharedWeights { get; } = new();

    /// <summary>
    /// The routed experts left on disk (<see cref="TaskLoadOptions.Experts"/>), shared by all graphs compiled from this model, or null when
    /// the option is off. <see cref="Runtime.Experts.ExpertStore.Statistics"/> has the cache's hit rate and the bytes read.
    /// </summary>
    public Runtime.Experts.ExpertStore? DiskExperts => _diskExperts.Value;

    private readonly Lazy<Runtime.Experts.ExpertStore?> _diskExperts;

    /// <summary>
    /// Loads <see cref="TaskLoadOptions.ModelPath"/> (plus <see cref="TaskLoadOptions.Auxiliary"/>) through the loader's importers and
    /// architectures: the one load path of every model kind. Nothing is compiled until a client or
    /// <see cref="Compile"/> asks for a graph; text generation is a view of the loaded model (<c>new LlmModel(model)</c>).
    /// </summary>
    /// <param name="loader">The model loader (from the service container: <c>services.AddSharplight()</c>).</param>
    /// <param name="options">Model path, devices and compile settings; kept for every later compilation. <see cref="TaskLoadOptions.Devices"/>
    /// may be empty for a model that is only inspected or sized (compiling it then fails).</param>
    /// <param name="cancellationToken">Abandons the model (its lifetime token): cancels loading between stages
    /// and every later compilation of the model (<see cref="CancellationToken"/>), which then throws <see cref="OperationCanceledException"/>.</param>
    /// <returns>The loaded model; the caller disposes it after every client created from it.</returns>
    /// <exception cref="OperationCanceledException">The load was cancelled; what it opened is released.</exception>
    /// <exception cref="ArgumentException">No model path is configured.</exception>
    /// <exception cref="NotSupportedException">No registered importer or architecture adapter handles the model.</exception>
    public static TaskModel Load(ModelLoader loader, TaskLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrEmpty(options.ModelPath))
        {
            throw new ArgumentException("TaskLoadOptions.ModelPath is not set.", nameof(options));
        }

        return Load(loader, options.ModelPath, options, cancellationToken);
    }

    /// <summary>
    /// <see cref="Load(ModelLoader, TaskLoadOptions, CancellationToken)"/> of a path the caller keeps apart from the options (hosted model
    /// loaders, package compilation), so shared options need not be copied; <see cref="TaskLoadOptions.ModelPath"/> is not used.
    /// </summary>
    internal static TaskModel Load(ModelLoader loader, string path, TaskLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(options);
        return Load(loader, options, (adapter, statistics, token, transform) => loader.Load(path, options.Auxiliary, adapter, statistics, options.Log, token, transform,
            options.EffectiveFragmentationCheck()),
            cancellationToken);
    }

    /// <summary>
    /// Builds the model from sources that are already open: those of <see cref="ModelLoader.Open"/>, the file starts of
    /// <see cref="ModelLoader.OpenHeader"/> (a partial download, which can be sized but not run: reading weights that are not there fails),
    /// or a source an importer opened from memory. <see cref="TaskLoadOptions.ModelPath"/> and <see cref="TaskLoadOptions.Auxiliary"/> are
    /// not used.
    /// </summary>
    /// <param name="loader">The model loader (from the service container).</param>
    /// <param name="sources">The sources; the model owns their resources (also when building it fails).</param>
    /// <param name="options">Devices and compile settings, as for <see cref="Load(ModelLoader, TaskLoadOptions, CancellationToken)"/>.</param>
    /// <param name="cancellationToken">Abandons the model: cancels the build and the model's later compilations.</param>
    /// <returns>The loaded model; the caller disposes it.</returns>
    /// <exception cref="OperationCanceledException">The load was cancelled; the sources are released.</exception>
    /// <exception cref="NotSupportedException">No registered architecture adapter handles the model.</exception>
    public static TaskModel Load(ModelLoader loader, ModelSourceSet sources, TaskLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(sources);
        ArgumentNullException.ThrowIfNull(options);
        return Load(loader, options, (adapter, statistics, token, transform) => loader.Load(sources, adapter, statistics, options.Log, token, transform),
            cancellationToken);
    }

    private static TaskModel Load(ModelLoader loader, TaskLoadOptions options,
        Func<AdapterOptions, LoadStatisticsRecorder, CancellationToken, Func<ModelSourceSet, ModelSourceSet>?, (ModelDefinition Definition, ModelSource Source)> load,
        CancellationToken cancellationToken)
    {
        var stopwatch = Stopwatch.StartNew();
        var adapter = options.LoadAdapter();
        var cancellation = LinkedCancellation.Of(cancellationToken, CancellationToken.None);
        var statistics = new LoadStatisticsRecorder(options.Progress);
        ModelDefinition definition;
        ModelSource source;
        try
        {
            (definition, source) = load(adapter, statistics, cancellation.Token,
                HalfPrecisionMatrices.Enabled(options.WeightStorage, options.Devices) ? HalfPrecisionMatrices.Transform : null);
        }
        catch
        {
            cancellation.Dispose();
            throw;
        }

        var kvStates = definition.States.Where(st => st.Kind is StateKind.KeyCache or StateKind.ValueCache).ToList();
        int kept = kvStates.Count(st => st.Type != adapter.KvCacheType);
        if (kept > 0 && adapter.KvCacheType.BlockSize > 1)
        {
            options.Log?.Invoke($"KV cache: {kept} of {kvStates.Count} caches stay f16 (rows are not whole {adapter.KvCacheType} blocks).");
        }

        var model = new TaskModel(definition, source, options, loader.Architectures, cancellation, statistics);
        options.Log?.Invoke($"Loaded {definition.Name} ({definition.Architecture}, {model.Description.Kind}, components "
            + $"{string.Join(", ", model.Description.Components.Select(c => c.Role))}): {definition.Weights.Count} tensors, "
            + $"{definition.WeightBytes / 1e9:F2} GB [{stopwatch.ElapsedMilliseconds} ms]");
        return model;
    }

    /// <summary>Loads the model on a background thread, returning at once (see <see cref="Load(ModelLoader, TaskLoadOptions, CancellationToken)"/>).</summary>
    /// <param name="loader">The model loader.</param>
    /// <param name="options">Model path, devices and compile settings.</param>
    /// <param name="cancellationToken">Abandons the model: cancels loading and the model's later compilations.</param>
    /// <returns>The loaded model.</returns>
    public static Task<TaskModel> LoadAsync(ModelLoader loader, TaskLoadOptions options, CancellationToken cancellationToken = default)
        => BackgroundCompute.RunAsync(() => Load(loader, options, cancellationToken), cancellationToken);

    /// <summary>
    /// The canonical metadata of a component (<see cref="ModelComponent.Metadata"/>), or of the whole model when <paramref name="role"/>
    /// is <see langword="null"/>.
    /// </summary>
    /// <param name="role">The component role, or <see langword="null"/>.</param>
    /// <exception cref="KeyNotFoundException">The model has no component with this role.</exception>
    public IReadOnlyDictionary<string, object> Metadata(string? role = null)
        => role is null ? Definition.SourceMetadata : Description.Component(role).Metadata(Definition.SourceMetadata);

    /// <summary>
    /// Builds the tokenizer of a component: its <see cref="ModelComponentAttachments.Tokenizer"/> attachment when it has one, else the
    /// tokenizer in the component's canonical metadata (or the whole model's when <paramref name="role"/> is null).
    /// </summary>
    /// <param name="role">The component role, or <see langword="null"/>.</param>
    /// <exception cref="NotSupportedException">The model describes no supported tokenizer.</exception>
    public ITokenizer CreateTokenizer(string? role = null)
    {
        if (role is not null && Description.Component(role).Attachments.ContainsKey(ModelComponentAttachments.Tokenizer))
        {
            return TokenizerFactory.Create(TokenizerData.FromJson(ReadAttachment(role, ModelComponentAttachments.Tokenizer)));
        }

        return TokenizerFactory.Create(TokenizerData.FromMetadata(Metadata(role)));
    }

    /// <summary>The bytes of an attachment of a component (<see cref="ModelComponent.Attachments"/>).</summary>
    /// <param name="role">The component role.</param>
    /// <param name="name">The attachment's local name in the component.</param>
    /// <exception cref="KeyNotFoundException">The component or attachment does not exist.</exception>
    public byte[] ReadAttachment(string role, string name)
    {
        var component = Description.Component(role);
        if (!component.Attachments.TryGetValue(name, out var stored) || !Definition.Attachments.TryGetValue(stored, out var source))
        {
            throw new KeyNotFoundException($"Component '{role}' of {Definition.Name} has no attachment '{name}'.");
        }

        var bytes = new byte[source.ByteLength];
        source.Read(0, bytes);
        return bytes;
    }

    /// <summary>A graph of a component: the one named <paramref name="graph"/>, or the component's first graph.</summary>
    /// <param name="role">The component role.</param>
    /// <param name="graph">One of the component's graph names, or <see langword="null"/> for its first graph.</param>
    /// <exception cref="KeyNotFoundException">The component does not exist or has no such graph.</exception>
    public ComputeGraph ComponentGraph(string role, string? graph = null)
    {
        var component = Description.Component(role);
        string? name = graph is null ? component.Graphs.FirstOrDefault() : component.Graphs.FirstOrDefault(g => g == graph);
        return name is not null
            ? Definition.Graph(name)
            : throw new KeyNotFoundException($"Component '{role}' of {Definition.Name} has no graph{(graph is null ? "" : $" '{graph}'")}.");
    }

    /// <summary>
    /// Compiles a graph of a component onto the configured devices, with the component's default symbol bounds
    /// (<see cref="ModelComponent.SymbolBounds"/>) under <paramref name="symbolBounds"/>; consults and records precompiled artifacts. Bounds
    /// of the row symbol (<see cref="WellKnown.TokenSymbol"/>) and the context symbol (<see cref="WellKnown.ContextSymbol"/>) replace
    /// <see cref="TaskLoadOptions.MaxBatchTokens"/> and <see cref="TaskLoadOptions.ContextLength"/> (a speech decoder's fixed context, for
    /// example), as in package precompilation. With <paramref name="dimensions"/> the graph is taken from the model rebuilt with other fixed
    /// sizes (<see cref="DefinitionFor"/>).
    /// </summary>
    /// <param name="role">The component role.</param>
    /// <param name="graph">One of the component's graph names, or <see langword="null"/> for its first graph.</param>
    /// <param name="symbolBounds">Bounds that override the component's defaults, or <see langword="null"/>.</param>
    /// <param name="dimensions">Fixed sizes by name (<see cref="AdapterOptions.Dimensions"/>), or <see langword="null"/> for the built ones.</param>
    /// <param name="cancellationToken">A request's own token, besides the model's (<see cref="CancellationToken"/>): a client's lazy first
    /// compile stops when the request that triggered it is cancelled. It cancels this compilation only: the compiled model it returns is not
    /// tied to it, so clients may cache it for later requests. A cancelled compilation throws <see cref="OperationCanceledException"/> and
    /// caches nothing, so the next request compiles again.</param>
    /// <exception cref="KeyNotFoundException">The component does not exist or has no such graph.</exception>
    /// <exception cref="OperationCanceledException">The request or the model was cancelled.</exception>
    public CompiledModel CompileComponent(string role, string? graph = null, IReadOnlyDictionary<string, long>? symbolBounds = null,
        IReadOnlyDictionary<string, long>? dimensions = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var resolved = ResolveComponentGraph(role, graph, dimensions);
        return WithRequestToken(cancellationToken, token => CompileResolved(role, resolved, symbolBounds, allowReducedPrecision: null, token));
    }

    /// <summary>
    /// <see cref="CompileComponent"/> with f32-accurate products where the load computes at the default
    /// <see cref="MatrixPrecision.Strict"/>: the graph compiles at <see cref="MatrixPrecision.Full"/> then (f16 / bf16 weights read f32
    /// activations); a load that chose <see cref="MatrixPrecision.Fast"/> or <see cref="MatrixPrecision.Reduced"/> keeps its choice. For
    /// graphs that run once per request and whose output a few rounding steps change by far more than their size (#2557: MiniMax H3's
    /// vision tower, where an f16 rounding of the patch embedding's inputs grows into a massive-activation row of the text encoder).
    /// </summary>
    /// <param name="role">The component role.</param>
    /// <param name="graph">One of the component's graph names.</param>
    /// <param name="symbolBounds">Bounds that override the component's defaults, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">A request's own token (see <see cref="CompileComponent"/>).</param>
    internal CompiledModel CompileComponentFullPrecision(string role, string graph, IReadOnlyDictionary<string, long>? symbolBounds,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var resolved = ResolveComponentGraph(role, graph, null);
        return WithRequestToken(cancellationToken, token => CompileResolved(role, resolved, symbolBounds, allowReducedPrecision: null, token, fullPrecision: true));
    }

    /// <summary>
    /// The device memory <see cref="CompileComponent"/> of the graph would take with the component's default symbol bounds, before anything is
    /// compiled (<see cref="PlacementPlanner.Estimate(ComputeGraph, CompileOptions, IEnumerable{DeviceSlot}, int, long, long)"/> with the options
    /// the compilation would use; on the configured devices, or the stored weight bytes without devices). Task client factories size a model
    /// with it (<see cref="ITaskClientFactory.EstimateFootprint"/>).
    /// </summary>
    /// <param name="role">The component role.</param>
    /// <param name="graph">One of the component's graph names, or <see langword="null"/> for its first graph.</param>
    /// <param name="dimensions">Fixed sizes by name (<see cref="AdapterOptions.Dimensions"/>) as <see cref="CompileComponent"/> takes them, or
    /// <see langword="null"/> for the built ones.</param>
    /// <exception cref="KeyNotFoundException">The component does not exist or has no such graph.</exception>
    public ModelFootprint EstimateComponent(string role, string? graph = null, IReadOnlyDictionary<string, long>? dimensions = null)
        => EstimateResolved(role, ResolveComponentGraph(role, graph, dimensions));

    /// <summary>The graph <see cref="CompileComponent"/> would compile (the definition rebuilt for <paramref name="dimensions"/> when given).</summary>
    internal ComputeGraph ResolveComponent(string role, string graph, IReadOnlyDictionary<string, long>? dimensions)
        => ResolveComponentGraph(role, graph, dimensions);

    /// <summary><see cref="EstimateComponent"/> of a graph from <see cref="ResolveComponent"/>.</summary>
    internal ModelFootprint EstimateResolved(string role, ComputeGraph resolved)
        => PlacementPlanner.Estimate(resolved, EstimateOptions(role, resolved), Options.Devices);

    /// <summary>The compile options <see cref="EstimateResolved"/> sizes <paramref name="resolved"/> with.</summary>
    internal CompileOptions EstimateOptions(string role, ComputeGraph resolved)
    {
        var bounds = new Dictionary<string, long>(Description.Component(role).SymbolBounds, StringComparer.Ordinal);
        long? maxTokens = bounds.Remove(WellKnown.TokenSymbol, out long rows) ? rows : null;
        long? contextLength = bounds.Remove(WellKnown.ContextSymbol, out long context) ? context : null;
        return new CompileOptions
        {
            MaxTokens = maxTokens ?? Options.MaxBatchTokens,
            ContextLength = contextLength ?? Options.ContextLength,
            SymbolBounds = bounds,
            DisabledFeatures = Options.CompileDisabledFeatures(),
            MatrixPrecision = Options.CompileMatrixPrecision(),
            Performance = Options.Performance,
            ActivationPrecision = ActivationPrecisionOf(resolved.Name),
        };
    }

    /// <summary>
    /// The device memory <see cref="Compile"/> of <paramref name="graph"/> with these bounds would take, before anything is compiled (as
    /// <see cref="EstimateResolved"/> for a component graph; #2469: clients that compile a graph of their own).
    /// </summary>
    internal ModelFootprint EstimateGraph(ComputeGraph graph, IReadOnlyDictionary<string, long>? symbolBounds, long? maxTokens, long? contextLength)
        => PlacementPlanner.Estimate(graph, GraphEstimateOptions(graph, symbolBounds, maxTokens, contextLength), Options.Devices);

    /// <summary>The compile options <see cref="EstimateGraph"/> sizes <paramref name="graph"/> with.</summary>
    internal CompileOptions GraphEstimateOptions(ComputeGraph graph, IReadOnlyDictionary<string, long>? symbolBounds, long? maxTokens, long? contextLength)
    {
        return new CompileOptions
        {
            MaxTokens = maxTokens ?? Options.MaxBatchTokens,
            ContextLength = contextLength ?? Options.ContextLength,
            SymbolBounds = symbolBounds ?? new Dictionary<string, long>(),
            DisabledFeatures = Options.CompileDisabledFeatures(),
            MatrixPrecision = Options.CompileMatrixPrecision(),
            Performance = Options.Performance,
            ActivationPrecision = ActivationPrecisionOf(graph.Name),
        };
    }

    /// <summary>
    /// Runs a compilation of this model with a token that the model's token (<see cref="CancellationToken"/>) and, while
    /// <paramref name="compile"/> runs, <paramref name="requestToken"/> cancel. Compiled segments keep the token of their options (later
    /// uploads and streamed fills observe it), so the request's token is detached once the compilation returns: a cached result is not
    /// poisoned by the request ending later. A result whose token the request cancelled in the meantime is disposed and the call throws.
    /// </summary>
    private CompiledModel WithRequestToken(CancellationToken requestToken, Func<CancellationToken, CompiledModel> compile)
    {
        if (!requestToken.CanBeCanceled)
        {
            return compile(_cancellation.Token);
        }

        // Not disposed: the compiled model keeps its token. The registration on the model's token goes with the model's source.
        var source = CancellationTokenSource.CreateLinkedTokenSource(_cancellation.Token);
        CompiledModel compiled;
        using (requestToken.Register(static s => ((CancellationTokenSource)s!).Cancel(), source))
        {
            compiled = compile(source.Token);
        }

        if (source.IsCancellationRequested)
        {
            // The request ended between the compilation's last check and the registration's removal: the result's token is cancelled.
            compiled.Dispose();
            _cancellation.Token.ThrowIfCancellationRequested();
            throw new OperationCanceledException(requestToken);
        }

        return compiled;
    }

    /// <summary>
    /// The activation precision (<see cref="CompileOptions.ActivationPrecision"/>) every later compilation of a component graph uses,
    /// decided once per graph name: <see cref="ActivationPrecision.BFloat16"/> when the graph's activations exceed f16's safe range
    /// (<see cref="ActivationRange.FitsHalf"/>), measured by one run of the graph instrumented with <see cref="ActivationRangeProbe"/>,
    /// otherwise <see cref="ActivationPrecision.Half"/>. Nothing is measured, and the result is <see cref="ActivationPrecision.Half"/>,
    /// when <see cref="TaskLoadOptions.MatrixPrecision"/> is not <see cref="MatrixPrecision.Reduced"/> or no configured device multiplies f16 matrices (the CPU). The
    /// measured range is recorded in the model's compilation artifacts (<see cref="Artifacts"/>, stored with a package by
    /// <see cref="CompilationArtifacts.Export"/> of <see cref="Artifacts"/>) and read from there by later loads. Thread-safe; concurrent callers for one graph share one
    /// measurement.
    /// </summary>
    /// <param name="role">The component role.</param>
    /// <param name="graph">One of the component's graph names.</param>
    /// <param name="dimensions">Fixed sizes to measure at (<see cref="DefinitionFor"/>), small ones being cheapest; <see langword="null"/>
    /// for the built ones.</param>
    /// <param name="prepare">Sets the inputs and symbols of the measuring run: a small, representative input.</param>
    /// <returns>The precision the graph's compilations use from now on.</returns>
    /// <exception cref="KeyNotFoundException">The component does not exist or has no such graph.</exception>
    public ActivationPrecision CalibrateActivationPrecision(string role, string graph, IReadOnlyDictionary<string, long>? dimensions,
        Action<CompiledModel, RunParameters> prepare)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ArgumentNullException.ThrowIfNull(prepare);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!Options.ReducedPrecision || !Options.Devices.Any(slot => HasHalfMatrices(slot.Device)))
        {
            return ActivationPrecision.Half;
        }

        return _activationPrecisions.GetOrAdd(graph, _ => new Lazy<ActivationPrecision>(() => MeasureActivationPrecision(role, graph, dimensions, prepare))).Value;
    }

    private ActivationPrecision MeasureActivationPrecision(string role, string graph, IReadOnlyDictionary<string, long>? dimensions,
        Action<CompiledModel, RunParameters> prepare)
    {
        var stopwatch = Stopwatch.StartNew();
        var instrumented = ActivationRangeProbe.Instrument(ResolveComponentGraph(role, graph, dimensions));
        string key = ActivationRangeKeyPrefix + Convert.ToHexString(Sha256.HashData(Encoding.UTF8.GetBytes(instrumented.Dump())), 0, 12);
        var cache = Options.Devices.Select(slot => Artifacts.For(slot.Device)).FirstOrDefault(c => c is not null);
        ActivationRange range;
        if (cache is not null && cache.TryGet(key, out var stored) && stored.Length == sizeof(float))
        {
            range = new ActivationRange(BitConverter.ToSingle(stored.Span), Location: null);
        }
        else
        {
            try
            {
                // Strict products: every activation exact, none lost to an earlier overflow.
                using var compiled = CompileResolved(role, instrumented, symbolBounds: null, allowReducedPrecision: false, _cancellation.Token);
                var parameters = new RunParameters();
                prepare(compiled, parameters);
                compiled.Run(parameters);
                range = ActivationRangeProbe.Read(compiled, parameters);
            }
            catch (InsufficientMemoryException e)
            {
                // Not measurable now (the device is full): keep f16 as without the measurement, and measure again next load.
                Options.Log?.Invoke($"Activation range of '{graph}' not measured: {e.Message}");
                return ActivationPrecision.Half;
            }

            cache?.Put(key, BitConverter.GetBytes(range.MaxMagnitude));
        }

        Options.Log?.Invoke(string.Create(CultureInfo.InvariantCulture,
            $"Activation range of '{graph}': max |x| {range.MaxMagnitude:G4}{(range.Location is null ? " (stored)" : $" at '{range.Location}'")} -> {range.Precision} activations [{stopwatch.ElapsedMilliseconds} ms]"));
        return range.Precision;
    }

    private bool HasHalfMatrices(IComputeDevice device)
    {
        var features = DeviceFeatures.Effective(device.EnabledFeatures, Options.CompileDisabledFeatures());
        return features.Contains(DeviceFeatures.MatrixF16) || features.Contains(DeviceFeatures.MatrixF16Small);
    }

    private ComputeGraph ResolveComponentGraph(string role, string? graph, IReadOnlyDictionary<string, long>? dimensions)
    {
        if (dimensions is null || dimensions.Count == 0)
        {
            return ComponentGraph(role, graph);
        }

        var component = Description.Component(role);
        string name = (graph is null ? component.Graphs.FirstOrDefault() : component.Graphs.FirstOrDefault(g => g == graph))
            ?? throw new KeyNotFoundException($"Component '{role}' of {Definition.Name} has no graph{(graph is null ? "" : $" '{graph}'")}.");
        return DefinitionFor(dimensions).Graph(name);
    }

    private CompiledModel CompileResolved(string role, ComputeGraph graph, IReadOnlyDictionary<string, long>? symbolBounds, bool? allowReducedPrecision,
        CancellationToken cancellationToken, bool fullPrecision = false)
    {
        var bounds = new Dictionary<string, long>(Description.Component(role).SymbolBounds, StringComparer.Ordinal);
        foreach (var (symbol, bound) in symbolBounds ?? new Dictionary<string, long>())
        {
            bounds[symbol] = bound;
        }

        long? maxTokens = bounds.Remove(WellKnown.TokenSymbol, out long rows) ? rows : null;
        long? contextLength = bounds.Remove(WellKnown.ContextSymbol, out long context) ? context : null;
        return CompileOnDevices(graph, bounds, maxTokens, contextLength, allowReducedPrecision ?? Options.ReducedPrecision, cancellationToken,
            fullPrecision: fullPrecision);
    }

    /// <summary>
    /// The model rebuilt by its architecture adapter with other fixed sizes (<see cref="AdapterOptions.Dimensions"/>, e.g. the
    /// <c>height</c> and <c>width</c> of an image generator's graphs), sharing this model's weights; built once per set of sizes and
    /// kept while the model lives. Works for models loaded from any format, <c>.slm</c> packages included, because the adapter rebuilds
    /// the graphs from the canonical metadata and weights the definition keeps.
    /// </summary>
    /// <param name="dimensions">The sizes by name; empty for <see cref="Definition"/> itself.</param>
    /// <exception cref="NotSupportedException">No registered adapter builds the model's architecture.</exception>
    public ModelDefinition DefinitionFor(IReadOnlyDictionary<string, long> dimensions)
    {
        ArgumentNullException.ThrowIfNull(dimensions);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (dimensions.Count == 0)
        {
            return Definition;
        }

        string key = string.Join(",", dimensions.OrderBy(d => d.Key, StringComparer.Ordinal)
            .Select(d => string.Create(CultureInfo.InvariantCulture, $"{d.Key}={d.Value}")));
        return _variants.GetOrAdd(key, _ => new Lazy<ModelDefinition>(() => Rebuild(dimensions))).Value;
    }

    private ModelDefinition Rebuild(IReadOnlyDictionary<string, long> dimensions)
    {
        var stopwatch = Stopwatch.StartNew();
        var source = new ModelSource
        {
            Format = Source.Format,
            Architecture = Definition.Architecture,
            Metadata = Definition.SourceMetadata,
            Weights = Definition.Weights,
            FormatData = Source.FormatData,
            Path = Source.Path,
            Artifacts = Source.Artifacts,
        };
        var definition = Architectures.Build(new ModelSourceSet { Primary = source }, Options.Adapter.WithDimensions(dimensions), Options.Log);
        Options.Log?.Invoke($"Rebuilt {Definition.Name} for {string.Join(", ", dimensions.Select(d => $"{d.Key}={d.Value}"))} [{stopwatch.ElapsedMilliseconds} ms]");
        return definition;
    }

    /// <summary>
    /// Compiles one graph of the model onto the configured devices (pipeline split, fallback, stored artifacts and shared weights as
    /// configured in <see cref="Options"/>).
    /// </summary>
    /// <param name="graph">The graph, e.g. <see cref="ComponentGraph"/>.</param>
    /// <param name="symbolBounds">Upper bounds of further dynamic symbols the graph declares, or <see langword="null"/>.</param>
    /// <param name="maxTokens">Upper bound of the row symbol per run, or <see langword="null"/> for <see cref="TaskLoadOptions.MaxBatchTokens"/>.</param>
    /// <param name="contextLength">Upper bound of the context symbol, or <see langword="null"/> for <see cref="TaskLoadOptions.ContextLength"/>.</param>
    /// <param name="cancellationToken">A request's own token besides the model's; it cancels this compilation only (the result is not tied
    /// to it and may be cached).</param>
    /// <exception cref="OperationCanceledException">The request or the model was cancelled.</exception>
    /// <exception cref="InvalidOperationException">The model was loaded without devices.</exception>
    public CompiledModel Compile(ComputeGraph graph, IReadOnlyDictionary<string, long>? symbolBounds = null, long? maxTokens = null, long? contextLength = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return WithRequestToken(cancellationToken, token => CompileOnDevices(graph, symbolBounds, maxTokens, contextLength, Options.ReducedPrecision, token));
    }

    /// <summary>
    /// Compiles a graph that reads and writes the states of <paramref name="owner"/> (the same <see cref="StateDefinition"/> objects) instead of holding
    /// its own (<see cref="CompileOptions.StateScope"/>; e.g. a graph that loads a prompt cache into a flow graph's device caches, #1575). Dispose it
    /// before the owner. Null when the owner's segments are not all on one device (the states would not be the owner's).
    /// </summary>
    /// <param name="graph">The graph.</param>
    /// <param name="owner">The compiled model whose states the graph uses.</param>
    /// <param name="symbolBounds">Upper bounds of the graph's symbols, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels the compilation.</param>
    internal CompiledModel? CompileSharingStates(ComputeGraph graph, CompiledModel owner, IReadOnlyDictionary<string, long>? symbolBounds,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(owner);
        if (owner.StateScope is null || SingleDevice(owner) is not { } device)
        {
            return null;
        }

        cancellationToken.ThrowIfCancellationRequested();
        var compiled = WithRequestToken(cancellationToken,
            token => CompileOnDevices(graph, symbolBounds, null, null, Options.ReducedPrecision, token, owner.StateScope));
        if (SingleDevice(compiled) != device)
        {
            compiled.Dispose();
            return null;
        }

        return compiled;
    }

    /// <summary>The one device all segments of a compiled model run on (none streamed), else null.</summary>
    /// <param name="compiled">The compiled model.</param>
    internal static IComputeDevice? SingleDevice(CompiledModel compiled)
    {
        var devices = compiled.Plan.Segments.Select(s => compiled.Plan.Slots[s.DeviceSlot].Device).Distinct().ToList();
        return devices.Count == 1 && compiled.Plan.StreamedSegments.Count == 0 ? devices[0] : null;
    }

    private CompiledModel CompileOnDevices(ComputeGraph graph, IReadOnlyDictionary<string, long>? symbolBounds, long? maxTokens, long? contextLength,
        bool allowReducedPrecision, CancellationToken cancellationToken, object? stateScope = null, bool fullPrecision = false)
    {
        ArgumentNullException.ThrowIfNull(graph);
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();
        if (Options.Devices.Count == 0)
        {
            throw new InvalidOperationException($"{Definition.Name} was loaded without devices (TaskLoadOptions.Devices): it can be inspected but not compiled.");
        }

        var stopwatch = Stopwatch.StartNew();
        // allowReducedPrecision false (a calibration run measures exact activations): reduced precision compiles strictly.
        var precision = Options.CompileMatrixPrecision();
        if (!allowReducedPrecision && precision == MatrixPrecision.Reduced)
        {
            precision = MatrixPrecision.Strict;
        }

        if (fullPrecision && precision == MatrixPrecision.Strict)
        {
            precision = MatrixPrecision.Full;
        }

        var placement = new PlacementOptions
        {
            Devices = [.. Options.Devices],
            Fallback = Options.Fallback,
            DeviceReserveBytes = Options.DeviceReserveBytes ?? PlacementOptions.DefaultReserveFor(Options.Devices),
            SegmentReserveBytes = Options.PlacementSegmentReserveBytes(),
            SplitExperts = Options.PlacementSplitExperts(),
            ReproducibleSplitDecode = Options.Experts.ReproducibleDecode,
            Compile = new CompileOptions
            {
                MaxTokens = maxTokens ?? Options.MaxBatchTokens,
                ContextLength = contextLength ?? Options.ContextLength,
                SymbolBounds = symbolBounds ?? new Dictionary<string, long>(),
                DisabledFeatures = Options.CompileDisabledFeatures(),
                MatrixPrecision = precision,
                SegmentTiming = Options.SegmentTiming,
                TimingLog = Options.CompileTimingLog(),
                WeightWarmup = Options.EffectiveWeightWarmup(),
                ExactSingleRowActivations = Options.ExactSingleRowActivations,
                Performance = Options.Performance,
                ActivationPrecision = ActivationPrecisionOf(graph.Name),
                CacheFor = Artifacts.For,
                Progress = Statistics,
                CancellationToken = cancellationToken,
                SharedWeights = SharedWeights,
                DiskExperts = DiskExperts,
                StateScope = stateScope,
            },
        };
        var compiled = CompiledModel.Compile(graph, placement);
        Track(compiled);
        Options.Log?.Invoke($"Compiled '{graph.Name}' in {stopwatch.ElapsedMilliseconds} ms\n{compiled.Plan.Describe()}");
        return compiled;
    }

    /// <summary>
    /// The activation precision compilations of the graph named <paramref name="graph"/> use: what
    /// <see cref="CalibrateActivationPrecision"/> decided for it, else <see cref="ActivationPrecision.Half"/>.
    /// </summary>
    /// <param name="graph">A graph name.</param>
    public ActivationPrecision ActivationPrecisionOf(string graph)
        => _activationPrecisions.TryGetValue(graph, out var decided) && decided.IsValueCreated ? decided.Value : ActivationPrecision.Half;

    /// <summary>
    /// Accelerator memory the model's compilations hold now (#2446): <see cref="CompiledModel.AcceleratorMemoryBytes"/> of every graph compiled
    /// from it (<see cref="Compile"/>, <see cref="CompileComponent"/>, its clients' graphs) that is not disposed yet — weights (shared buffers
    /// counted once, by the compilation that allocated them), activation arenas and state. A host reports it as the model's resident bytes after
    /// the clients are prepared, as it does a chat model's engine figure. Driver memory outside the segments' buffers (context, modules) is not in it.
    /// </summary>
    public long DeviceMemoryBytes
    {
        get
        {
            lock (_compiled)
            {
                long bytes = 0;
                _compiled.RemoveAll(reference => !reference.TryGetTarget(out var compiled) || compiled.IsDisposed);
                foreach (var reference in _compiled)
                {
                    if (reference.TryGetTarget(out var compiled))
                    {
                        bytes += compiled.AcceleratorMemoryBytes;
                    }
                }

                return bytes;
            }
        }
    }

    /// <summary>The model's compilations for <see cref="DeviceMemoryBytes"/>, weakly: their owners (the clients) dispose them.</summary>
    private readonly List<WeakReference<CompiledModel>> _compiled = [];

    private void Track(CompiledModel compiled)
    {
        lock (_compiled)
        {
            _compiled.RemoveAll(reference => !reference.TryGetTarget(out var known) || known.IsDisposed);
            _compiled.Add(new WeakReference<CompiledModel>(compiled));
        }
    }

    /// <summary>Releases the weight memory of the definition (memory maps, file handles).</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _cancellation.Dispose();
        if (_diskExperts.IsValueCreated)
        {
            _diskExperts.Value?.Dispose();
        }

        foreach (var resource in Definition.OwnedResources)
        {
            resource.Dispose();
        }
    }
}
