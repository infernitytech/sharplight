using System.Diagnostics;
using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Llm;

/// <summary>
/// High-level entry point: a loaded decoder-style language model (weights, tokenizer and chat template). Loading reads the
/// model file and builds its compute graphs; nothing is compiled or uploaded to a device until a session, batch decoder or
/// vision encoder is created from it. From a model you create
/// <list type="bullet">
/// <item><description>an <see cref="InferenceSession"/> plus a <see cref="Generator"/> for simple single-sequence generation,</description></item>
/// <item><description>a batch decoder (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>) for the continuous-batching <see cref="Serving.InferenceEngine"/>,</description></item>
/// <item><description>a <see cref="VisionEncoder"/> (<see cref="CreateVisionEncoder"/>) for image prompts.</description></item>
/// </list>
/// The model owns the weight memory: dispose it after everything created from it has been disposed. Creating sessions and
/// decoders is thread-safe; the created objects are not.
/// </summary>
/// <example>
/// <code>
/// using var services = SharplightDefaults.CreateServiceProvider();   // Sharplight: formats, architectures, providers, task layer
/// var loader = services.GetRequiredService&lt;ModelLoader&gt;();
/// using var model = LlmModel.Load(loader, "qwen3-4b-q4_k_m.gguf", new LlmLoadOptions { Devices = [new DeviceSlot { Device = gpu }] });
/// using var session = model.CreateSession();
/// var generator = new Generator(session, model.Tokenizer);
/// var options = new TextGenerationOptions { MaxNewTokens = 128, Sampling = SamplingOptions.Greedy };
/// foreach (var token in generator.Generate("The capital of France is", options))
/// {
///     Console.Write(token.Text);
/// }
/// </code>
/// </example>
public sealed class LlmModel : IDisposable
{
    /// <summary>The built model: architecture, hyper-parameters, weights and compute graphs.</summary>
    public ModelDefinition Definition { get; }
    /// <summary>The canonical model source the definition was built from (what a saved package stores).</summary>
    public ModelSource Source { get; }
    /// <summary>The model's tokenizer (shared; safe for concurrent use).</summary>
    public ITokenizer Tokenizer { get; }
    /// <summary>The Jinja chat template stored in the model file (<c>tokenizer.chat_template</c>), or null if it has none.</summary>
    public string? ChatTemplate { get; }
    /// <summary>
    /// Weight buffers shared by everything compiled from this model (sessions, batch decoders, the draft head): on devices that
    /// support it (<see cref="IComputeDevice.SharesWeights"/>) each tensor is uploaded once per device, so e.g. the MTP head reuses
    /// the decoder's embedding and LM head.
    /// </summary>
    public SharedWeights SharedWeights => _sharedWeights;

    /// <summary>
    /// The reasoning efforts the model steers its layers by (Raon-1's steering vectors; <see cref="TextGenerationOptions.ReasoningEffort"/>,
    /// <see cref="Serving.GenerationRequest.ReasoningEffort"/>); null for other models.
    /// </summary>
    public ReasoningEffortSteering? ReasoningEfforts { get; }

    /// <summary>The architectures the model was built with (prompt assembly for images: <see cref="ArchitectureCatalog.TryFindMultimodal"/>).</summary>
    public ArchitectureCatalog Architectures { get; }

    /// <summary>
    /// What the model is: its <see cref="ModelDefinition.Description"/>, or for models without one (every decoder LLM) the resolved
    /// text-generation description with one <c>decoder</c> component.
    /// </summary>
    public ModelDescription Description => ModelDescription.Resolve(Definition);

    /// <summary>
    /// The routed experts left on disk (<see cref="TaskLoadOptions.ExpertsOnDisk"/>), shared by every session and decoder of the model, or null
    /// when the option is off. <see cref="Runtime.Experts.ExpertStore.Statistics"/> has the cache's hit rate and the bytes read.
    /// </summary>
    public Runtime.Experts.ExpertStore? DiskExperts => _diskExperts.Value;

    private readonly Lazy<Runtime.Experts.ExpertStore?> _diskExperts;
    private readonly bool _ownsDiskExperts;
    private readonly SharedWeights _sharedWeights;
    private readonly LlmLoadOptions _options;
    private readonly CompilationArtifacts _artifacts;
    private readonly bool _ownsDefinition;
    private readonly LinkedCancellation _cancellation;
    private readonly LoadStatisticsRecorder _statistics;

    /// <summary>
    /// How the model was loaded and compiled so far: time per load stage, and per device the kernels compiled or taken from caches, the
    /// pipelines created or taken from stored device code and the stored device code rejected. Every later compilation of the model
    /// (sessions, batch decoders, encoders) adds to it; a view of a <see cref="TaskModel"/> shares the task model's statistics.
    /// </summary>
    public ModelLoadStatistics LoadStatistics => _statistics.Snapshot(_artifacts);

    private LlmModel(ModelDefinition def, ModelSource source, ITokenizer tok, LlmLoadOptions options, bool ownsDefinition, SharedWeights? sharedWeights,
        ArchitectureCatalog architectures, LinkedCancellation cancellation, TaskModel? taskModel = null, LoadStatisticsRecorder? statistics = null)
    {
        _cancellation = cancellation;
        _statistics = taskModel?.Statistics ?? statistics ?? new LoadStatisticsRecorder(options.Progress);
        _ownsDiskExperts = taskModel is null;
        _diskExperts = taskModel is null
            ? new Lazy<Runtime.Experts.ExpertStore?>(() => Runtime.Experts.ExpertStore.ForLoad(options))
            : new Lazy<Runtime.Experts.ExpertStore?>(() => taskModel.DiskExperts);
        Definition = def;
        ReasoningEfforts = ReasoningEffortSteering.Read(def);
        Architectures = architectures;
        Source = source;
        Tokenizer = tok;
        _options = options;
        _ownsDefinition = ownsDefinition;
        _sharedWeights = sharedWeights ?? new SharedWeights();
        _artifacts = options.Artifacts ?? new CompilationArtifacts(source.CompilationCaches);
        ChatTemplate = def.SourceMetadata.TryGetValue(CanonicalKeys.ChatTemplate, out var t) ? t as string : null;
    }

    /// <summary>
    /// The text-generation view of a model loaded by the task layer: shares the task model's definition, weight buffers and artifact
    /// routing and does not own them (disposing it releases nothing; the <see cref="TaskModel"/> does).
    /// </summary>
    /// <param name="model">A loaded model whose decoder graph is the text model (a text-generation model, or the language model of a speech synthesizer).</param>
    public static LlmModel FromTaskModel(TaskModel model)
    {
        var load = model.Options;
        var options = load as LlmLoadOptions ?? new LlmLoadOptions
        {
            Devices = [.. load.Devices],
            Fallback = load.Fallback,
            ReservePerDevice = load.ReservePerDevice,
            ContextLength = load.ContextLength > 0 ? load.ContextLength : Math.Min(8192, model.Definition.Property(WellKnown.ContextLength, 8192)),
            MaxBatchTokens = load.MaxBatchTokens,
            Adapter = load.Adapter,
            DisabledFeatures = new HashSet<string>(load.DisabledFeatures, StringComparer.Ordinal),
            BlockScaledFp8 = load.BlockScaledFp8,
            AllowReducedPrecision = load.AllowReducedPrecision,
            MatrixPrecision = load.MatrixPrecision,
            SegmentTiming = load.SegmentTiming,
            ReservePerSegment = load.ReservePerSegment,
            ExactSingleRowActivations = load.ExactSingleRowActivations,
            Log = load.Log,
            Progress = load.Progress,
            Artifacts = model.Artifacts,
            ExpertsOnDisk = load.ExpertsOnDisk,
            ExpertCacheBytes = load.ExpertCacheBytes,
            ExpertPrefillOnDevices = load.ExpertPrefillOnDevices,
            ExpertReadDepth = load.ExpertReadDepth,
            ExpertPredictionLayers = load.ExpertPredictionLayers,
        };
        var tokenizer = model.CreateTokenizer();
        // The task model's token already holds its options' token: the view's compilations are cancelled with the task model's.
        return new LlmModel(model.Definition, model.Source, tokenizer, options, ownsDefinition: false, model.SharedWeights, model.Architectures,
            LinkedCancellation.Of(model.CancellationToken, CancellationToken.None), model);
    }

    /// <summary>
    /// Creates the model's text-generation client (<see cref="ITextGenerator"/>): a session on <paramref name="graph"/> plus the
    /// sampling loop, behind the task API shared by every model kind. The client owns its session, not the model.
    /// </summary>
    /// <param name="graph">The decoder graph (<see cref="WellKnown.DecodeGraph"/> by default).</param>
    public ITextGenerator CreateTextGenerator(string graph = WellKnown.DecodeGraph) => new TextGenerator(this, graph, ownsModel: false);

    /// <summary>
    /// Loads <see cref="TaskLoadOptions.ModelPath"/> through the loader's importers and architectures (see
    /// <see cref="Load(ModelLoader, string, LlmLoadOptions, CancellationToken)"/>).
    /// </summary>
    /// <param name="loader">The model loader (from the service container: <c>services.AddSharplight()</c>).</param>
    /// <param name="options">Model path, devices and compile settings; also kept for later session / decoder creation.</param>
    /// <param name="cancellationToken">Abandons the model, like <see cref="TaskLoadOptions.CancellationToken"/>: cancels the load and every
    /// later compilation of the model (sessions, batch decoders, encoders).</param>
    /// <returns>The loaded model; the caller disposes it.</returns>
    /// <exception cref="ArgumentException">No model path is configured.</exception>
    /// <exception cref="NotSupportedException">No registered importer or architecture adapter handles the model.</exception>
    /// <exception cref="OperationCanceledException">The load was cancelled; what it opened is released.</exception>
    public static LlmModel Load(ModelLoader loader, LlmLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrEmpty(options.ModelPath))
        {
            throw new ArgumentException("LlmLoadOptions.ModelPath is not set.", nameof(options));
        }

        return Load(loader, options.ModelPath, options, cancellationToken);
    }

    /// <summary>
    /// Loads a model through the loader's importers and architectures (the host registers the formats and architectures it supports:
    /// <c>services.AddSharplight()</c> of the Sharplight package, or e.g. <c>services.AddGgufImporter().AddBuiltinArchitectures()</c>).
    /// </summary>
    /// <param name="loader">The model loader (from the service container).</param>
    /// <param name="path">Model file (GGUF, ...) or directory (Hugging Face layout), as understood by the registered importers.</param>
    /// <param name="options">Devices and compile settings; also kept for later session / decoder creation.</param>
    /// <returns>The loaded model; the caller disposes it. Nothing is compiled yet, so <see cref="TaskLoadOptions.Devices"/> may still be empty
    /// for a model that is only inspected.</returns>
    /// <param name="cancellationToken">Abandons the model, like <see cref="TaskLoadOptions.CancellationToken"/>: cancels the load and every
    /// later compilation of the model (sessions, batch decoders, encoders, draft heads).</param>
    /// <exception cref="NotSupportedException">No registered importer or architecture adapter handles the model.</exception>
    /// <exception cref="OperationCanceledException">The load was cancelled; what it opened is released.</exception>
    public static LlmModel Load(ModelLoader loader, string path, LlmLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(options);
        return Load(loader, options, (adapter, progress, token) => loader.Load(path, options.Auxiliary, adapter, progress, options.Log, token), cancellationToken);
    }

    /// <summary>
    /// Builds the model from opened sources: those of <see cref="ModelLoader.Open"/>, or the start of a file that an importer opened from memory
    /// (the first bytes of a download), which can be sized but not run.
    /// </summary>
    /// <param name="loader">The model loader (from the service container).</param>
    /// <param name="sources">The sources; the model owns their resources (also when building it fails).</param>
    /// <param name="options">Devices and compile settings; also kept for later session / decoder creation.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    /// <returns>The loaded model; the caller disposes it.</returns>
    /// <exception cref="NotSupportedException">No registered architecture adapter handles the model.</exception>
    public static LlmModel Load(ModelLoader loader, ModelSourceSet sources, LlmLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(sources);
        ArgumentNullException.ThrowIfNull(options);
        return Load(loader, options, (adapter, progress, token) => loader.Load(sources, adapter, progress, options.Log, token), cancellationToken);
    }

    /// <summary>
    /// Loads a model of which only the start of the file(s) may be there (a partial download),
    /// to size it, as far as its importer supports that (<see cref="IModelImporter.OpenHeader"/>): <see cref="M:Sharplight.Llm.LlmModel.EstimateFootprint(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Boolean,System.Nullable{System.Int32},System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> gives what it gives for the complete file. Reading weights that are not there fails, so a
    /// session or decoder can be created only when the files are complete.
    /// </summary>
    /// <param name="loader">The model loader (from the service container).</param>
    /// <param name="path">Model file or directory, possibly incomplete; <see cref="TaskLoadOptions.Auxiliary"/> files may be too.</param>
    /// <param name="options">Devices (may be empty) and compile settings.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    /// <returns>The model; the caller disposes it.</returns>
    /// <exception cref="NotSupportedException">No registered importer or architecture adapter handles the model.</exception>
    /// <exception cref="InvalidDataException">The file ends before the part that describes the model.</exception>
    public static LlmModel LoadHeader(ModelLoader loader, string path, LlmLoadOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(options);
        return Load(loader, options,
            (adapter, progress, token) => loader.Load(loader.OpenHeader(path, options.Auxiliary), adapter, progress, options.Log, token), cancellationToken);
    }

    private static LlmModel Load(ModelLoader loader, LlmLoadOptions options,
        Func<AdapterOptions, IProgress<LoadProgress>?, CancellationToken, (ModelDefinition Definition, ModelSource Source)> load, CancellationToken cancellationToken)
    {
        FeatureToggles.Apply(options.FeatureToggles);
        var sw = Stopwatch.StartNew();
        var cancellation = LinkedCancellation.Of(options.CancellationToken, cancellationToken);
        var statistics = new LoadStatisticsRecorder(options.Progress);
        var adapter = options.Adapter.With(options.KvCacheType ?? options.Adapter.KvCacheType,
            options.Adapter.ContextLength > 0 ? options.Adapter.ContextLength : options.ContextLength, RecurrentStateType(options));
        adapter.RequireKvCacheType |= options.KvCacheType is not null;
        ModelDefinition def;
        ModelSource source;
        try
        {
            (def, source) = load(adapter, statistics, cancellation.Token);
        }
        catch
        {
            cancellation.Dispose();
            throw;
        }

        var kvStates = def.States.Where(st => st.Kind is StateKind.KeyCache or StateKind.ValueCache).ToList();
        int kept = kvStates.Count(st => st.Type != adapter.KvCacheType);
        if (kept > 0 && adapter.KvCacheType.BlockSize > 1)
        {
            options.Log?.Invoke($"KV cache: {kept} of {kvStates.Count} caches stay f16 (rows are not whole {adapter.KvCacheType} blocks).");
        }

        var tok = TokenizerFactory.Create(TokenizerData.FromMetadata(def.SourceMetadata));
        options.Log?.Invoke($"Loaded {def.Name} ({def.Architecture}): {def.Weights.Count} tensors, {def.WeightBytes / 1e9:F2} GB, vocab {tok.VocabSize} [{sw.ElapsedMilliseconds} ms]");
        return new LlmModel(def, source, tok, options, ownsDefinition: true, sharedWeights: null, loader.Architectures, cancellation, statistics: statistics);
    }

    /// <summary>The recurrent state type of <see cref="LlmLoadOptions.RecurrentStateType"/>, after the diagnostic override.</summary>
    private static DataType RecurrentStateType(LlmLoadOptions options)
        => DiagnosticSwitches.RecurrentState ?? options.RecurrentStateType
           ?? (options.AllowReducedPrecision ? DataType.BF16 : options.Adapter.RecurrentStateType);

    /// <summary>
    /// Compiles the decoder onto the configured devices and returns a fresh single-sequence session. The session owns device
    /// memory for its share of the weights, the KV cache and the activations.
    /// </summary>
    /// <param name="graph">The graph to compile: <see cref="WellKnown.DecodeGraph"/> (text) or <see cref="WellKnown.DecodeMultimodalGraph"/> (text and images).</param>
    /// <param name="memoryLimit">Caps the bytes of the primary device used by this session (null: the devices as configured).</param>
    public InferenceSession CreateSession(string graph = WellKnown.DecodeGraph, long? memoryLimit = null)
    {
        var definition = Definition.Graph(graph);
        var layout = SessionLayout(definition, _options.ContextLength, BatchTokens);
        if (layout is not null && !SupportsPagedNodes(layout.Transform(definition).Graph, out string? why))
        {
            _options.Log?.Invoke($"Window-sized KV caches unavailable for the session ({why}); every cache keeps a row per position.");
            layout = null;
        }

        return CreateSession(layout, graph, memoryLimit);
    }

    /// <summary>
    /// A session without a context limit when every cache of <paramref name="graph"/> is read by sliding-window attention only (Moshi: the moshi package's
    /// <c>RingKVCache</c>): the one-slot paged form with window-sized rings (<see cref="SessionKvLayout.WindowOnly"/>), whose cache positions move back by
    /// whole rings when they reach the end of the block table (<see cref="InferenceSession.WrapsCachePositions"/>) while the rotary positions go on. Null
    /// when the graph has full caches or state of another kind, or window-sized caches are disabled or unsupported: use <see cref="CreateSession(string, long?)"/>.
    /// </summary>
    /// <param name="graph">The graph to compile.</param>
    /// <param name="rows">The most rows one pass takes (the ring holds the window plus a pass).</param>
    internal InferenceSession? CreateUnboundedSession(string graph, int rows)
    {
        var definition = Definition.Graph(graph);
        if (IsWindowKvDisabled || IsPagedKvDisabled || definition.TryInput(InputRole.EncoderOutput) is not null)
        {
            return null;
        }

        int blockSize = Serving.MultiSequenceDecoder.DefaultKvBlockSize;
        var (window, caches) = MultiSequence.WindowedCaches(definition);
        if (caches.Count == 0)
        {
            return null;
        }

        // Two rings of positions (the least SessionKvLayout.For takes): at the table's end the cache positions move back by one ring, which
        // leaves at least the window below them.
        int ring = SessionKvLayout.RingBlocks(window, rows, blockSize) * blockSize;
        var layout = SessionKvLayout.For(definition, 2 * ring, rows, blockSize);
        if (layout is not { WindowOnly: true } || !SupportsPagedNodes(layout.Transform(definition).Graph, out _))
        {
            return null;
        }

        return CreateSession(layout, graph, maxTokens: rows, wrapCachePositions: true);
    }

    /// <summary>
    /// <see cref="CreateSession(string, long?)"/> with the given cache layout: <paramref name="layout"/> null compiles the plain graph, otherwise
    /// its one-slot paged form (<see cref="SessionKvLayout"/>).
    /// </summary>
    /// <param name="layout">The cache layout, or null for the plain graph.</param>
    /// <param name="graph">The graph to compile.</param>
    /// <param name="memoryLimit">Caps the bytes of the primary device used by this session.</param>
    /// <param name="maxTokens">The most rows of one pass (default <see cref="BatchTokens"/>).</param>
    /// <param name="wrapCachePositions">Whether the session moves its cache positions back by whole rings (a <see cref="SessionKvLayout.WindowOnly"/> layout).</param>
    internal InferenceSession CreateSession(SessionKvLayout? layout, string graph = WellKnown.DecodeGraph, long? memoryLimit = null, int? maxTokens = null,
        bool wrapCachePositions = false)
    {
        var sw = Stopwatch.StartNew();
        var definition = Definition.Graph(graph);
        // A session reads the logits of a pass's last row only (InferenceSession binds R = 1), so the logits buffer holds one row, not a
        // batch's (485 MiB for a 248K vocabulary at 512 rows).

        var placement = PlacementFor(memoryLimit, layout is null ? _options.ContextLength : (int)layout.CacheRows, rowBound: 1, maxTokens: maxTokens,
            runBound: layout is null ? 0 : 1);

        var compiled = CompiledModel.Compile(WithSamplingHead(layout is null ? definition : layout.Transform(definition).Graph), placement);
        string window = layout is not { WindowRows: > 0 } ? "" : $", window-sized caches of {layout.WindowRows} rows for the {layout.Window}-key window layers";
        _options.Log?.Invoke($"Compiled '{graph}'{window} in {sw.ElapsedMilliseconds} ms\n{compiled.Plan.Describe()}");
        CompiledModel? encoder = null;
        if (compiled.Graph.TryInput(InputRole.EncoderOutput) is not null)
        {
            sw.Restart();
            // The source sequence is encoded in one pass (bidirectional attention), up to a context's length.
            int source = MaxSourceTokens(_options.ContextLength);
            encoder = CompiledModel.Compile(Definition.Graph(WellKnown.EncodeGraph), PlacementFor(memoryLimit, _options.ContextLength, 1, source));
            _options.Log?.Invoke($"Compiled '{WellKnown.EncodeGraph}' in {sw.ElapsedMilliseconds} ms\n{encoder.Plan.Describe()}");
        }

        ReportReady(graph);
        return new InferenceSession(compiled, encoder, Definition.Property(WellKnown.DecoderStartToken, 0), TextPositionAxes, layout,
            wrapCachePositions && layout is not null ? (int)layout.CacheRows : _options.ContextLength, ReasoningEfforts, wrapCachePositions);
    }

    /// <summary>
    /// The window-sized cache layout of a session over <paramref name="graph"/> (<see cref="SessionKvLayout"/>), or null when the graph has no
    /// window-sized caches, is an encoder-decoder graph, or <see cref="DeviceFeatures.WindowKv"/> or <see cref="DeviceFeatures.PagedKv"/> is
    /// disabled: the session then keeps a row per position in every cache.
    /// </summary>
    private SessionKvLayout? SessionLayout(ComputeGraph graph, int contextLength, int rows)
        => IsWindowKvDisabled || IsPagedKvDisabled || graph.TryInput(InputRole.EncoderOutput) is not null
            ? null
            : SessionKvLayout.For(graph, contextLength, rows, Serving.MultiSequenceDecoder.DefaultKvBlockSize);

    /// <summary>
    /// True for masked-diffusion language models (Dream, LLaDA; the model has a <see cref="WellKnown.DenoiseGraph"/>): they generate with a
    /// <see cref="DiffusionGenerator"/> (<see cref="CreateDiffusionGenerator"/>) instead of a token-by-token session.
    /// </summary>
    public bool IsDiffusion => Definition.Graphs.ContainsKey(WellKnown.DenoiseGraph);

    /// <summary>
    /// Compiles the denoising pass of a masked-diffusion model onto the configured devices for sequences of up to the context length
    /// (prompt plus generated span).
    /// </summary>
    /// <exception cref="InvalidOperationException">The model is not a diffusion model or its vocabulary has no mask token.</exception>
    public DiffusionGenerator CreateDiffusionGenerator()
    {
        int maskToken = DiffusionMaskToken();
        int context = DiffusionContext(null);
        var runner = PackedBatchRunner.Compile(Definition, WellKnown.DenoiseGraph, WellKnown.LogitsOutput, [.. _options.Devices], _options.Fallback, context, 1,
            _options.CompileDisabledFeatures(), CacheFor, _options.Log, _options.CompileMatrixPrecision(), _cancellation.Token);
        ReportReady(WellKnown.DenoiseGraph);
        return new DiffusionGenerator(runner, Tokenizer, maskToken, Definition.Property(WellKnown.DiffusionShiftLogits, false));
    }

    /// <summary>
    /// The batch decoder of a masked-diffusion model: the denoising pass compiled for passes of up to <paramref name="context"/> rows holding
    /// up to <paramref name="slots"/> sequences (see <see cref="Serving.DiffusionBatchDecoder"/>).
    /// </summary>
    private Serving.DiffusionBatchDecoder CreateDiffusionDecoder(int slots, int context)
    {
        int maskToken = DiffusionMaskToken();
        var runner = PackedBatchRunner.Compile(Definition, WellKnown.DenoiseGraph, WellKnown.LogitsOutput, [.. _options.Devices], _options.Fallback, context,
            Math.Max(1, slots), _options.CompileDisabledFeatures(), CacheFor, _options.Log, _options.CompileMatrixPrecision(), _cancellation.Token);
        ReportReady(WellKnown.DenoiseGraph);
        return new Serving.DiffusionBatchDecoder(runner, Math.Max(1, slots), context, maskToken, Definition.Property(WellKnown.DiffusionShiftLogits, false));
    }

    /// <summary>The mask token of a masked-diffusion model.</summary>
    /// <exception cref="InvalidOperationException">The model is not a diffusion model or its vocabulary has no mask token.</exception>
    private int DiffusionMaskToken()
    {
        if (!IsDiffusion)
        {
            throw new InvalidOperationException($"{Definition.Name} is not a masked-diffusion model.");
        }

        if (!Definition.SourceMetadata.TryGetValue(CanonicalKeys.TokenizerMaskId, out var mask))
        {
            throw new InvalidOperationException($"{Definition.Name}: the vocabulary declares no mask token.");
        }

        return Convert.ToInt32(mask, System.Globalization.CultureInfo.InvariantCulture);
    }

    /// <summary>The longest sequence a diffusion pass handles: the requested context, the load options' or the model's.</summary>
    private int DiffusionContext(int? contextLength)
        => contextLength is > 0 ? contextLength.Value : _options.ContextLength > 0 ? _options.ContextLength : Definition.Property(WellKnown.ContextLength, 4096);

    /// <summary>
    /// True for encoder-decoder models (T5, ...; the model has an <see cref="WellKnown.EncodeGraph"/>): a session encodes the prompt as
    /// the source sequence and generates the decoder's output from the start token (see <see cref="InferenceSession.IsEncoderDecoder"/>).
    /// </summary>
    public bool IsEncoderDecoder => Definition.Graphs.ContainsKey(WellKnown.EncodeGraph);

    /// <summary>
    /// Creates the decoder the serving layer batches requests over: with <paramref name="slots"/> &gt; 1 and a graph whose
    /// stateful ops all have multi-sequence forms, a <see cref="Serving.MultiSequenceDecoder"/> (rows of up to
    /// <paramref name="slots"/> sequences per forward pass, each with <paramref name="contextLength"/> tokens of context,
    /// default the load option); otherwise a single-slot <see cref="Serving.SessionBatchDecoder"/>. A masked-diffusion model
    /// (<see cref="IsDiffusion"/>) gets a <see cref="Serving.DiffusionBatchDecoder"/> whose denoising passes hold up to <paramref name="slots"/>
    /// sequences of up to <paramref name="contextLength"/> tokens (prompt plus span; the remaining parameters do not apply).
    /// </summary>
    /// <param name="slots">Sequences decoded together.</param>
    /// <param name="contextLength">Context per sequence (default <see cref="TaskLoadOptions.ContextLength"/>).</param>
    /// <param name="memoryLimit">Device bytes the decoder may use, or null for the devices as configured.</param>
    /// <param name="maxLogitsRows">
    /// Logits rows one step may return (default <paramref name="slots"/>, one per sequence). Speculative decoding needs
    /// <c>slots · (draft tokens + 1)</c>; each extra row costs <c>vocabulary · 4</c> bytes of activations.
    /// </param>
    /// <param name="kvCacheTokens">
    /// Paged KV cache: one pool of this many tokens (in blocks of <see cref="Serving.MultiSequenceDecoder.DefaultKvBlockSize"/>)
    /// shared by all slots, each slot growing up to <paramref name="contextLength"/> as its sequence needs, so many short
    /// sequences fit in the memory of a few long ones, with prefix caching by block content. Null: the default,
    /// <see cref="DefaultKvCacheTokens"/> (paged with every slot's full context where the devices run the paged kernels). 0: every
    /// slot owns <paramref name="contextLength"/> cache rows (contiguous cache, prefix reuse only within a slot).
    /// </param>
    /// <param name="stateSnapshots">
    /// Paged cache of a model with recurrent state (gated delta nets, Mamba, RWKV, conv): snapshots of that state kept for prefix
    /// caching, each the size of one slot's recurrent state (null: <see cref="DefaultStateSnapshots"/>; 0: no prefix caching for such models).
    /// </param>
    /// <param name="draftTokens">
    /// Speculative decoding: the most draft tokens per sequence and step the decoder must verify and roll back (0: none). Models
    /// with recurrent state get their recurrent ops compiled in rollback form for <c>draftTokens + 1</c> rows (see
    /// <see cref="Graph.RecurrentRollback"/>; <see cref="Serving.IBatchDecoder.MaxSpeculativeRows"/>), and a single slot still
    /// gets a multi-sequence decoder. Size <paramref name="maxLogitsRows"/> for the verification rows as well. Steps of up to
    /// <c>draftTokens + 1</c> rows compute every row as a single-row step would (<see cref="CompileOptions.RowInvariantRows"/>),
    /// so verified greedy output is token-identical to decoding without speculation. Only verification steps (an input
    /// <see cref="Serving.SequenceInput.Speculative"/>) take those kernels: prompt chunks of 2 .. <c>draftTokens + 1</c> rows and plain
    /// decode rows run the batched ones, as a decoder without drafts does (#794; GPU compiles hold both forms).
    /// </param>
    /// <param name="mediaInput">
    /// Compile the <see cref="WellKnown.DecodeMultimodalGraph"/> (<see cref="SupportsMediaInput"/>): inputs may carry image or audio embedding
    /// rows (<see cref="Serving.SequenceInput.Embeddings"/>) and explicit M-RoPE positions, so image and audio requests are batched with text
    /// ones. Each step then uploads an embedding row per token row (zeros for text). Ignored when the model has no such graph.
    /// </param>
    /// <param name="windowSlots">
    /// Paged cache of a model with sliding-window layers: the slots whose windows the pool of the window-sized caches is sized for (null: all,
    /// so it never runs out). Fewer cost less memory (Gemma 4 31B: ~0.85 GiB per slot at the default 2048 rows per step); the engine then
    /// admits, schedules and preempts by free window blocks too, so more sequences than that run at once only while some of them are
    /// shorter than a window (<see cref="Serving.IBatchDecoder.KvWindowBlocksFree"/>).
    /// </param>
    public Serving.IBatchDecoder CreateBatchDecoder(int slots, int? contextLength = null, long? memoryLimit = null, int? maxLogitsRows = null,
        long? kvCacheTokens = null, int draftTokens = 0, int? stateSnapshots = null, bool mediaInput = false, int? windowSlots = null)
        => CreateBatchDecoder(slots, contextLength, memoryLimit, maxLogitsRows, kvCacheTokens, draftTokens, stateSnapshots, mediaInput, singleSlotSession: true, windowSlots);

    /// <summary>
    /// <see cref="CreateBatchDecoder(int, int?, long?, int?, long?, int, int?, bool, int?)"/> that compiles the multi-sequence decoder for a single slot
    /// without drafts too (<paramref name="singleSlotSession"/> false), with a paged pool of one context by default: benchmarks of one
    /// sequence then measure the decoder (and window-sized KV pool) of one slot instead of a two-slot decoder's (#247).
    /// </summary>
    internal Serving.IBatchDecoder CreateBatchDecoder(int slots, int? contextLength, long? memoryLimit, int? maxLogitsRows, long? kvCacheTokens,
        int draftTokens, int? stateSnapshots, bool mediaInput, bool singleSlotSession, int? windowSlots = null)
    {
        if (IsDiffusion)
        {
            return CreateDiffusionDecoder(slots, DiffusionContext(contextLength));
        }

        string graphName = mediaInput && SupportsMediaInput ? WellKnown.DecodeMultimodalGraph : WellKnown.DecodeGraph;
        var graph = Definition.Graph(graphName);
        string? why = null;
        if (IsEncoderDecoder)
        {
            why = "encoder-decoder model";
        }

        if ((slots <= 1 && draftTokens <= 0 && singleSlotSession) || IsEncoderDecoder || !Graph.MultiSequence.IsSupported(graph, out why))
        {
            if (slots > 1 || draftTokens > 0 || !singleSlotSession)
            {
                _options.Log?.Invoke($"Multi-sequence decoding unavailable ({why}); serving one sequence at a time.");
            }

            return new Serving.SessionBatchDecoder(CreateSession(graphName, memoryLimit: memoryLimit));
        }
        int ctx = contextLength ?? _options.ContextLength;
        var sw = Stopwatch.StartNew();
        long rowBound = Math.Max(slots, maxLogitsRows ?? 1);
        long tokens = kvCacheTokens ?? (singleSlotSession || IsPagedKvDisabled ? DefaultKvCacheTokens(slots, ctx) : (long)Math.Max(1, slots) * ctx);
        long paged = tokens > 0 && SupportsPagedKv(graph, slots, ctx) ? PagedRows(tokens) : 0;
        var (stepRows, fitted) = FitDecoder(graph, slots, ctx, memoryLimit, rowBound, paged, kvCacheTokens is null, stateSnapshots, draftTokens, windowSlots);
        paged = fitted;
        int snapshots = paged > 0 ? stateSnapshots ?? DefaultStateSnapshots(slots, paged) : 0;
        var placement = PlacementFor(memoryLimit, ctx, rowBound, maxTokens: stepRows);
        var dec = Serving.MultiSequenceDecoder.Create(graph, slots, ctx, stepRows, placement, UsesDeviceSampling, paged,
            rollbackRows: draftTokens > 0 ? draftTokens + 1 : 0, hiddenOutput: DraftHiddenSource, textPositionAxes: TextPositionAxes, invariantRows: draftTokens > 0 ? draftTokens + 1 : 0,
            stateSnapshots: snapshots, windowKv: !IsWindowKvDisabled, efforts: ReasoningEfforts,
            windowMargin: Serving.MultiSequenceDecoder.WindowKvMarginFor(draftTokens), windowSlots: windowSlots);
        string window = dec.KvWindow > 0
            ? $", window-sized caches for the {dec.KvWindow}-key window layers ({dec.KvWindowBlocksTotal} blocks, {dec.KvWindowBlocksTotal / Math.Max(1, dec.KvWindowSlotBlocks)} full windows)"
            : "";
        string kv = paged > 0 ? $", paged KV cache of {paged} tokens{window}{(dec.KvStateSnapshots > 0 ? $" with {dec.KvStateSnapshots} recurrent-state snapshots" : "")}" : ", contiguous KV cache";
        _options.Log?.Invoke($"Compiled '{graphName}' for {slots} sequences x {ctx} tokens{kv} in {sw.ElapsedMilliseconds} ms\n{dec.Compiled.Plan.Describe()}");
        ReportReady(graphName);
        return dec;
    }

    /// <summary>
    /// The bytes <see cref="FitDecoder"/> fits a multi-sequence decoder by: weights, state (KV pool of <paramref name="pool"/> rows with the
    /// window-sized caches steps of <paramref name="rows"/> rows need, recurrent-state snapshots, rollback records) and the rows-dependent part
    /// of the activation estimate (the granule and resident share are left to the reserve).
    /// </summary>
    internal long DecoderNeed(ComputeGraph graph, int slots, int ctx, long rowBound, int rows, long pool, int? stateSnapshots, int draftTokens,
        int? windowSlots = null)
    {
        long window = pool > 0 && !IsWindowKvDisabled
            ? Serving.MultiSequenceDecoder.WindowCacheRows(graph, slots, rows, pool / Serving.MultiSequenceDecoder.DefaultKvBlockSize,
                margin: Serving.MultiSequenceDecoder.WindowKvMarginFor(draftTokens), windowSlots: windowSlots)
            : 0;
        ModelFootprint At(int stepRows) => PlacementPlanner.Estimate(graph, new CompileOptions
        {
            MaxTokens = stepRows,
            ContextLength = ctx,
            SymbolBounds = new Dictionary<string, long> { ["R"] = Math.Min(rowBound, stepRows) },
        }, slots, pool, window);
        var fp = At(rows);
        long snapshots = pool > 0 ? RecurrentStateBytesPerSlot * (stateSnapshots ?? DefaultStateSnapshots(slots, pool)) : 0;
        long records = draftTokens > 0 ? Graph.RecurrentRollback.RecordStateBytes(graph, slots, draftTokens + 1) : 0;
        return fp.WeightBytes + fp.StateBytes + snapshots + records + Math.Max(0, fp.ActivationBytes - At(1).ActivationBytes);
    }

    /// <summary>Fewest rows per step <see cref="FitDecoder"/> lowers a batch decoder to.</summary>
    public const int MinDecoderStepRows = 128;

    /// <summary>
    /// Rows per step and paged cache rows of a multi-sequence decoder (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>): <see cref="BatchTokens"/> and
    /// <paramref name="paged"/>, or, when the decoder would not fit the devices with them and there is no fallback device to place layers on,
    /// a default-sized pool (<paramref name="shrinkPool"/>) shrunk to what fits (at least one full context and a block per slot, as the hosting
    /// loader shrinks it), and where even that does not fit, the largest halving of the rows (at least <see cref="MinDecoderStepRows"/>, the slots'
    /// decode rows and <see cref="PrefixPassRows"/>) that does. The rows of a step size the window-sized KV pool (it holds a step's new rows
    /// next to every slot's window: 2048 rows of Gemma 4 31B's window layers are 1.5 GiB) and the activations, so a long context or many slots
    /// load with shorter prompt passes instead of being refused (#210). Fits means weights, state and the rows-dependent part of the
    /// activation estimate within the devices' available memory less the reserve: the placement planner's own bound, which leaves the reserve
    /// to the activation arena, library workspaces and driver allocations.
    /// </summary>
    private (int Rows, long Paged) FitDecoder(ComputeGraph graph, int slots, int ctx, long? memoryLimit, long rowBound, long paged, bool shrinkPool,
        int? stateSnapshots, int draftTokens, int? windowSlots)
    {
        int rows = BatchTokens;
        var devices = DevicesWithLimit(memoryLimit);
        if (_options.Fallback is not null || devices.Count == 0)
        {
            return (rows, paged);
        }

        long reserve = _options.ReservePerDevice ?? (memoryLimit is null ? DefaultReserve : 0);
        long capacity = devices.Sum(slot => Math.Max(0, (slot.MemoryLimit ?? slot.Device.AvailableMemory) - reserve));
        long Need(int r, long pool) => DecoderNeed(graph, slots, ctx, rowBound, r, pool, stateSnapshots, draftTokens, windowSlots);
        long need = Need(rows, paged);
        if (need <= capacity)
        {
            return (rows, paged);
        }

        long block = Serving.MultiSequenceDecoder.DefaultKvBlockSize;
        long least = shrinkPool && paged > 0 ? Math.Min(paged, PagedRows(ctx + slots * block)) : paged;
        int floor = Math.Max(Math.Max(MinDecoderStepRows, PrefixPassRows), slots * (Math.Max(0, draftTokens) + 1));
        int chosen = rows;
        while (chosen > floor && Need(chosen, least) > capacity)
        {
            chosen = Math.Max(floor, chosen / 2);
        }

        if (Need(chosen, least) > capacity)
        {
            // Nothing fits: compile as asked, so that the planner's refusal describes the decoder that was asked for.
            return (rows, paged);
        }

        long pool = least;
        if (least < paged)
        {
            // The largest pool (whole blocks) that fits at these rows.
            long lo = least / block;
            long hi = paged / block;
            while (lo < hi)
            {
                long mid = lo + (hi - lo + 1) / 2;
                if (Need(chosen, mid * block) <= capacity)
                {
                    lo = mid;
                }
                else
                {
                    hi = mid - 1;
                }
            }

            pool = lo * block;
        }

        string what = (chosen < rows ? $"rows per step {chosen} instead of {rows}" : "")
            + (chosen < rows && pool < paged ? ", " : "") + (pool < paged ? $"paged KV cache shrunk to {pool} tokens" : "");
        if (what.Length > 0)
        {
            _options.Log?.Invoke($"The {slots}-sequence decoder needs {need / 1048576} MiB of {capacity / 1048576} MiB available: {what}.");
        }

        return (chosen, pool);
    }

    /// <summary>
    /// The paged KV cache size <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> uses when none is given: <paramref name="slots"/> full contexts (the
    /// memory a contiguous cache reserves), or 0 (contiguous) for a single slot without speculation, which is served by a
    /// single-sequence session, or when <see cref="DeviceFeatures.PagedKv"/> is disabled for the load or the process.
    /// </summary>
    /// <param name="slots">Sequences decoded together.</param>
    /// <param name="contextLength">Context per sequence (default <see cref="TaskLoadOptions.ContextLength"/>).</param>
    public long DefaultKvCacheTokens(int slots, int? contextLength = null)
    {
        if (slots <= 1 || IsPagedKvDisabled)
        {
            return 0;
        }

        return (long)slots * (contextLength ?? _options.ContextLength);
    }

    /// <summary>
    /// Recurrent-state snapshots a paged decoder keeps for prefix caching by default (each costs one slot's recurrent state,
    /// <see cref="RecurrentStateBytesPerSlot"/>): as many as fit in half the KV pool's memory or 512 MiB, whichever is more,
    /// at least 2 and at most two per slot (a shared prefix and a conversation's last prompt per sequence); 0 for attention-only models.
    /// </summary>
    /// <param name="slots">Sequences decoded together.</param>
    /// <param name="kvCacheTokens">Tokens of the paged KV cache.</param>
    public int DefaultStateSnapshots(int slots, long kvCacheTokens)
    {
        long state = RecurrentStateBytesPerSlot;
        if (state <= 0)
        {
            return 0;
        }

        long budget = Math.Max(KvBytesPerToken * kvCacheTokens / 2, 512L << 20);
        return (int)Math.Clamp(budget / state, 2, Math.Max(2, 2L * slots));
    }

    /// <summary>Bytes of recurrent state (everything but KV caches) one sequence of the decode graph holds; 0 for attention-only models.</summary>
    public long RecurrentStateBytesPerSlot => Definition.Graph(WellKnown.DecodeGraph).States.Select(v => v.State!)
        .Where(s => !Graph.MultiSequence.IsKvState(s) && s.Shape.IsStatic).Sum(s => s.Type.ByteSize(s.Shape.Elements()));

    /// <summary>
    /// Device bytes one token of a paged KV cache takes over all layers (from the graph's cache states; 0 without KV caches). Window-sized
    /// caches (<see cref="DeviceFeatures.WindowKv"/>) hold a fixed number of rows and do not count.
    /// </summary>
    public long KvBytesPerToken
    {
        get
        {
            var graph = Definition.Graph(WellKnown.DecodeGraph);
            var options = new CompileOptions { MaxTokens = 1, ContextLength = 1, SymbolBounds = new Dictionary<string, long> { ["R"] = 1 } };
            long rows = 64 * Serving.MultiSequenceDecoder.DefaultKvBlockSize;
            // Window-sized caches (when on) take a fixed number of rows, so they add nothing per token.
            long window = IsWindowKvDisabled ? 0 : rows;
            long large = PlacementPlanner.Estimate(graph, options, 2, 2 * rows, window).StateBytes;
            long small = PlacementPlanner.Estimate(graph, options, 2, rows, window).StateBytes;
            return Math.Max(0, (large - small) / rows);
        }
    }

    private bool IsPagedKvDisabled => _options.DisabledFeatures.Contains(DeviceFeatures.PagedKv, StringComparer.OrdinalIgnoreCase)
        || DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.PagedKv);

    /// <summary>Whether window-sized caches (<see cref="DeviceFeatures.WindowKv"/>) are disabled for the load or the process.</summary>
    private bool IsWindowKvDisabled => _options.DisabledFeatures.Contains(DeviceFeatures.WindowKv, StringComparer.OrdinalIgnoreCase)
        || DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.WindowKv);

    /// <summary>
    /// Whether the paged forms of the decode graph's cache ops run on the configured devices (<see cref="DeviceFeatures.PagedKv"/>): every
    /// device that would execute them supports them (or the CPU fallback does when no accelerator is configured).
    /// </summary>
    private bool SupportsPagedKv(ComputeGraph graph, int slots, int contextLength)
    {
        if (IsPagedKvDisabled)
        {
            return false;
        }

        int bs = Serving.MultiSequenceDecoder.DefaultKvBlockSize;
        var paged = Graph.MultiSequence.Transform(graph, slots, bs, (contextLength + bs - 1) / bs).Graph;
        if (!SupportsPagedNodes(paged, out string? why))
        {
            _options.Log?.Invoke($"Paged KV cache unavailable ({why}); using the contiguous cache.");
            return false;
        }

        return true;
    }

    /// <summary>Whether every device that would execute them runs the paged cache ops of <paramref name="paged"/> (a paged multi-sequence graph).</summary>
    private bool SupportsPagedNodes(ComputeGraph paged, out string? why)
    {
        var devices = _options.Devices.Select(d => d.Device).ToList();
        foreach (var n in paged.Nodes)
        {
            if (n.Inputs.Any(v => v.Input?.Role is InputRole.KvBlockTable or InputRole.KvWindowBlockTable) && devices.Any(d => !d.Supports(n).IsSupported))
            {
                why = $"{n.Op.Name} has no paged form on {string.Join(", ", devices.Where(d => !d.Supports(n).IsSupported).Select(d => d.Info.Name))}";
                return false;
            }
        }

        why = null;
        return true;
    }

    /// <summary>
    /// True when the model ships a multi-token-prediction draft head (<see cref="WellKnown.DraftGraph"/>), so
    /// <see cref="CreateMtpSpeculator"/> works.
    /// </summary>
    public bool HasDraftHead => Definition.Graphs.ContainsKey(WellKnown.DraftGraph);

    /// <summary>The decode-graph output the draft head reads as hidden states (<see cref="WellKnown.DraftHiddenSource"/>).</summary>
    private string DraftHiddenSource => Definition.Properties.TryGetValue(WellKnown.DraftHiddenSource, out var v) && v is string s ? s : WellKnown.HiddenOutput;

    /// <summary>Leading position axes that carry a text token's position (<see cref="WellKnown.TextPositionAxes"/>).</summary>
    private int TextPositionAxes => Definition.Property(WellKnown.TextPositionAxes, WellKnown.DefaultTextPositionAxes);

    /// <summary>
    /// Compiles the model's multi-token-prediction head (<see cref="WellKnown.DraftGraph"/>) into a speculator for an
    /// <see cref="Serving.InferenceEngine"/> (<see cref="Serving.EngineOptions.Speculator"/>) over a decoder from
    /// <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with the same <paramref name="slots"/>, context and <paramref name="draftTokens"/>. The head
    /// has its own KV cache (one attention layer per MTP layer); its embedding and LM head are the decoder's buffers on devices that
    /// share weights (<see cref="SharedWeights"/>). The speculator is a <see cref="Serving.Speculative.MtpSpeculator"/>, or for a block
    /// drafter (<see cref="WellKnown.DraftBlockSize"/>, DFlash) a <see cref="Serving.Speculative.BlockDraftSpeculator"/> that drafts
    /// <paramref name="draftTokens"/> (at most the block length − 1) in one pass.
    /// </summary>
    /// <param name="slots">Slots of the target decoder.</param>
    /// <param name="draftTokens">Drafts proposed per sequence and step (1 to 4 are typical).</param>
    /// <param name="contextLength">Context per sequence (default <see cref="TaskLoadOptions.ContextLength"/>).</param>
    /// <param name="kvCacheTokens">The target decoder's paged KV cache size (null: <see cref="DefaultKvCacheTokens"/>; 0: contiguous).</param>
    /// <param name="mediaInput">
    /// The target decoder takes media rows (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with media input): the head is compiled from
    /// <see cref="WellKnown.DraftMultimodalGraph"/> where the model has it, so rows before an image or audio row see that row's embedding.
    /// </param>
    /// <exception cref="NotSupportedException">The model has no draft head.</exception>
    public Serving.Speculative.ISpeculator CreateMtpSpeculator(int slots, int draftTokens, int? contextLength = null, long? kvCacheTokens = null, bool mediaInput = false)
    {
        kvCacheTokens ??= DefaultKvCacheTokens(slots, contextLength);
        if (!HasDraftHead)
        {
            throw new NotSupportedException($"{Definition.Name} has no multi-token-prediction head.");
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(draftTokens, 1);
        int ctx = contextLength ?? _options.ContextLength;
        var sw = Stopwatch.StartNew();
        string graphName = mediaInput && Definition.Graphs.ContainsKey(WellKnown.DraftMultimodalGraph) ? WellKnown.DraftMultimodalGraph : WellKnown.DraftGraph;
        var graph = Definition.Graph(graphName);
        if (Definition.Property(WellKnown.DraftBlockSize, 0) is > 0 and var blockSize)
        {
            return CreateBlockDraftSpeculator(graph, slots, draftTokens, blockSize, ctx, kvCacheTokens, sw);
        }

        var placement = PlacementFor(null, ctx, rowBound: slots);
        // A paged head cache gets a block per slot more than the target's: its rows run up to draftTokens past the target's.
        long paged = kvCacheTokens is > 0 ? PagedRows(kvCacheTokens.Value + (long)slots * (draftTokens + Serving.MultiSequenceDecoder.DefaultKvBlockSize)) : 0;
        // With a device sampling head the draft tokens (greedy) are chosen on the device: only token ids come back.
        var dec = Serving.MultiSequenceDecoder.Create(graph, slots, ctx, BatchTokens, placement, UsesDeviceSampling, paged, textPositionAxes: TextPositionAxes);
        _options.Log?.Invoke($"Compiled '{graphName}' for {slots} sequences, {draftTokens} drafts, in {sw.ElapsedMilliseconds} ms\n{dec.Compiled.Plan.Describe()}");
        ReportReady(graphName);   // placement, compile and upload progress come through the compile options
        var tokenMap = Definition.Properties.TryGetValue(WellKnown.DraftTokenMap, out var map) ? map as int[] : null;
        bool anchored = Definition.Properties.TryGetValue(WellKnown.DraftAnchored, out var a) && a is true;
        return new Serving.Speculative.MtpSpeculator(dec, draftTokens, tokenMap, anchored);
    }

    /// <summary>A block drafter (<see cref="WellKnown.DraftBlockSize"/>) as a <see cref="Serving.Speculative.BlockDraftSpeculator"/>.</summary>
    private Serving.Speculative.BlockDraftSpeculator CreateBlockDraftSpeculator(Graph.ComputeGraph graph, int slots, int draftTokens, int blockSize, int ctx,
        long? kvCacheTokens, Stopwatch sw)
    {
        bool anchor = Definition.Property(WellKnown.DraftSampleFromAnchor, false);
        int blockRows = anchor ? Math.Min(draftTokens, blockSize) : Math.Min(draftTokens, blockSize - 1) + 1;
        if (Definition.Property(WellKnown.DraftBlockWindowRows, 0) is var windowRows && windowRows > blockRows)
        {
            graph = ShortenBlockWindows(graph, windowRows - blockRows);
        }

        var placement = PlacementFor(null, ctx, rowBound: (long)slots * blockRows, maxTokens: Math.Max(BatchTokens, slots * blockRows));
        // The block runs past the target's rows; its rows are cut after every pass.
        long paged = kvCacheTokens is > 0 ? PagedRows(kvCacheTokens.Value + (long)slots * (blockRows + Serving.MultiSequenceDecoder.DefaultKvBlockSize)) : 0;
        // The context pass (DFlash / DSpark): steps that only feed context rows write the drafter's caches without running its layers.
        var context = DiagnosticSwitches.DraftContextPass && Definition.Graphs.TryGetValue(WellKnown.DraftContextGraph, out var c) ? c : null;
        var dec = Serving.MultiSequenceDecoder.Create(graph, slots, ctx, (int)placement.Compile.MaxTokens, placement, deviceSampling: false, paged,
            textPositionAxes: TextPositionAxes, contextGraph: context);
        _options.Log?.Invoke($"Compiled '{WellKnown.DraftGraph}' (block drafter) for {slots} sequences, {draftTokens} drafts, in {sw.ElapsedMilliseconds} ms\n{dec.Compiled.Plan.Describe()}");
        ReportReady(WellKnown.DraftGraph);
        var tokenMap = Definition.Properties.TryGetValue(WellKnown.DraftTokenMap, out var map) ? map as int[] : null;
        return new Serving.Speculative.BlockDraftSpeculator(dec, draftTokens, blockSize, Definition.Property(WellKnown.DraftMaskToken, 0),
            Definition.Property(WellKnown.DraftConvTaps, 0), Definition.Property(WellKnown.DraftLatticeCandidates, 0), tokenMap,
            Definition.Property(WellKnown.DraftMarkovHead, false), anchor, Definition.Property(WellKnown.DraftConfidence, false));
    }

    /// <summary>
    /// The draft graph with the windows of its non-causal windowed attention shortened by <paramref name="rows"/>: they count from a block's last
    /// row and were sized for blocks of <see cref="WellKnown.DraftBlockWindowRows"/> rows, so with shorter blocks every row still sees the
    /// anchor's window (DSpark's block-uniform mask).
    /// </summary>
    private static Graph.ComputeGraph ShortenBlockWindows(Graph.ComputeGraph graph, int rows)
    {
        var rewriter = new Graph.Optimization.GraphRewriter(graph);
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name == "CachedAttention" && !n.Attributes.Get("causal", true) && !n.Attributes.Get(Graph.StandardOps.RowWindowAttribute, false)
                && n.Attributes.Get("window", 0L) is var window && window > 0
                && !rewriter.TryRewrite(n, n.Op, n.Attributes.With("window", Math.Max(1L, window - rows)), n.Inputs))
            {
                throw new InvalidOperationException($"The window of '{n.Outputs[0].Name}' could not be shortened for {rows} fewer block rows.");
            }
        }

        return rewriter.HasChanges ? rewriter.Build() : graph;
    }

    /// <summary>
    /// Device memory a placement keeps free when <see cref="TaskLoadOptions.ReservePerDevice"/> is not set: 1 GiB, or 512 MiB with a fallback
    /// device (CPU offload), where every 640 MiB is another layer of routed experts on the GPU and a compilation that runs out of memory is
    /// placed again with the shortfall kept free (<see cref="CompiledModel.Compile"/>). Measured on Qwen3.5-122B-A10B (CUDA, 512 rows per
    /// pass): the activation arena, library workspaces and driver allocations the plan does not count leave ~60-570 MiB of the reserve unused
    /// (benchmarks.md §62).
    /// </summary>
    private long DefaultReserve => DiagnosticSwitches.DeviceReserve ?? (_options.Fallback is null ? 1L << 30 : 512L << 20);

    /// <summary>Largest rows per forward pass chosen automatically (<see cref="TaskLoadOptions.MaxBatchTokens"/> 0).</summary>
    public const int AutomaticMaxBatchTokens = 2048;

    /// <summary>
    /// Smallest rows per forward pass chosen automatically, and the choice on CPU-only placements (512, the fixed default before
    /// the automatic choice).
    /// </summary>
    public const int AutomaticMinBatchTokens = 512;

    private int? _batchTokens;

    /// <summary>
    /// Rows per forward pass of this model's sessions and batch decoders (prompts are prefilled in chunks of this many tokens):
    /// <see cref="TaskLoadOptions.MaxBatchTokens"/>, or when that is 0 (the default of <see cref="LlmLoadOptions"/>) the largest of
    /// <see cref="AutomaticMaxBatchTokens"/>, 1024 and <see cref="AutomaticMinBatchTokens"/> (at most the context length times
    /// <see cref="LlmLoadOptions.Sequences"/>) whose
    /// estimated footprint (<see cref="PlacementPlanner.Estimate"/>: weights, one sequence's state, activations) fits the devices'
    /// available memory and whose activations fit the devices' largest buffer (<see cref="IComputeDevice.LargestWeightBuffer"/>: the activation
    /// arena is one buffer). With routed experts that may stay on disk (<see cref="DiskExperts"/>) on a placement that offloads anyway (CPU only,
    /// or the footprint at the smallest choice exceeds the devices), the largest (<see cref="AutomaticMaxBatchTokens"/>): every prompt pass
    /// reads nearly every expert. Fixed by the first compilation of the model, so every session and decoder agrees. A prefix language model
    /// (<see cref="VisionParameters.PrefixImageAttention"/>, PaliGemma) gets at least <see cref="PrefixPassRows"/>, also over a smaller
    /// <see cref="TaskLoadOptions.MaxBatchTokens"/>: its image + prompt prefix is one bidirectional block, whose rows must be in one pass.
    /// </summary>
    /// <remarks>
    /// Larger chunks fill the GPU better at prefill: one 2048-row pass instead of four 512-row passes takes 30-40 % less time on
    /// small models (fewer launches, larger GEMM grids, one attention pass over the prompt).
    /// </remarks>
    public int BatchTokens => _batchTokens ??= ResolveBatchTokens();

    private int ResolveBatchTokens()
    {
        int prefix = PrefixPassRows;
        if (_options.MaxBatchTokens > 0)
        {
            if (_options.MaxBatchTokens < prefix)
            {
                _options.Log?.Invoke($"Rows per forward pass: {prefix} instead of {_options.MaxBatchTokens} (an image + prompt prefix must fit one pass).");
                return prefix;
            }

            return _options.MaxBatchTokens;
        }

        int floor = Math.Max(AutomaticMinBatchTokens, prefix);
        var devices = _options.Devices.Where(slot => slot.Device.Info.Kind != DeviceKind.Cpu).ToList();
        int context = _options.ContextLength > 0 ? _options.ContextLength : AutomaticMaxBatchTokens;
        // Rows of one step may come from every sequence decoded together (serving slots), each up to its context.
        long stepRows = (long)context * Math.Max(1, _options.Sequences);
        int rows = (int)Math.Max(floor, Math.Min(AutomaticMaxBatchTokens, stepRows));
        long reserve = _options.ReservePerDevice ?? DefaultReserve;
        long capacity = devices.Sum(slot => Math.Max(0, (slot.MemoryLimit ?? slot.Device.AvailableMemory) - reserve));
        if (DiskExperts is not null && Definition.Graphs.TryGetValue(WellKnown.DecodeGraph, out var decode)
            && decode.Nodes.Any(PlacementPlanner.IsRoutedExpertProduct)
            && (devices.Count == 0 || SessionFootprint(floor, context).Total > capacity))
        {
            // Routed experts that may stay on disk, on a placement that offloads anyway: a prompt pass selects nearly every expert, so each
            // pass reads every layer's experts once; the largest pass reads them least often. A 1705-token prompt of Qwen3.6-35B-A3B read
            // 2.1-2.5x fewer bytes (31 / 23 against 65 / 57 GB with 1.5 / 4.2 GiB caches) and prefilled 0-12 % faster on a host that reads
            // 4 GB/s (docs/benchmarks.md section 144); on CUDA the larger activations cost about two layers of experts (decode -5 %).
            _options.Log?.Invoke($"Rows per forward pass: {rows} (automatic, experts on disk: the largest pass reads the experts least often).");
            return rows;
        }

        if (devices.Count == 0 || !Definition.Graphs.ContainsKey(WellKnown.DecodeGraph))
        {
            return floor;
        }

        // The activation arena is one buffer: on devices with a small largest buffer (phones, SHARPLIGHT_LIMIT_MAX_ALLOCATION; #766) it
        // bounds the rows per pass as well.
        long largest = devices.Min(slot => slot.Device.LargestWeightBuffer);
        while (rows > floor && SessionFootprint(rows, context) is var footprint && (footprint.Total > capacity || footprint.ActivationBytes > largest))
        {
            rows = Math.Max(floor, rows / 2);
        }

        _options.Log?.Invoke(largest == long.MaxValue
            ? $"Rows per forward pass: {rows} (automatic, {capacity / 1048576} MiB available)."
            : $"Rows per forward pass: {rows} (automatic, {capacity / 1048576} MiB available, largest buffer {largest / 1048576.0:0.##} MiB).");
        return rows;
    }

    /// <summary>Text rows a pass holds next to the image rows of a prefix language model's prompt (<see cref="PrefixPassRows"/>).</summary>
    public const int PrefixTextRows = 512;

    /// <summary>
    /// Rows a pass must hold for a prefix language model (<see cref="VisionParameters.PrefixImageAttention"/>, PaliGemma, whose fixed-size image
    /// rows and prompt are one bidirectional block): one image's rows plus <see cref="PrefixTextRows"/> (a prompt with more images or text needs a
    /// larger <see cref="TaskLoadOptions.MaxBatchTokens"/>); 0 for other models.
    /// </summary>
    public int PrefixPassRows
    {
        get
        {
            if (!SupportsMediaInput || VisionParameters.Of(Definition) is not { ImageAttention: VisionParameters.PrefixImageAttention, ImageSize: > 0, PatchSize: > 0 } p)
            {
                return 0;
            }

            int side = p.ImageSize / (p.PatchSize * Math.Max(1, p.SpatialMergeSize));
            return p.OutputTokenCount(side, side) + PrefixTextRows;
        }
    }

    /// <summary>Estimated footprint of a single-sequence session compiled for <paramref name="rows"/> rows per pass.</summary>
    private ModelFootprint SessionFootprint(int rows, int contextLength)
    {
        var graph = Definition.Graph(WellKnown.DecodeGraph);
        var layout = SessionLayout(graph, contextLength, rows);
        return PlacementPlanner.Estimate(graph, new CompileOptions
        {
            MaxTokens = rows,
            ContextLength = contextLength,
            SymbolBounds = new Dictionary<string, long> { ["R"] = rows },
        }, 1, layout?.CacheRows ?? 0, layout?.WindowRows ?? 0);
    }

    /// <summary>
    /// Whether decoders get a device sampling head: enabled by the options and the environment, and the logits are computed on an
    /// accelerator (the last device in pipeline order); on the CPU the head would save nothing over sampling the logits directly.
    /// </summary>
    private bool UsesDeviceSampling => _options.DeviceSampling && DiagnosticSwitches.DeviceSampling
        && _options.Devices.Count > 0 && _options.Devices[^1].Device.Info.Kind != DeviceKind.Cpu;

    private ComputeGraph WithSamplingHead(ComputeGraph graph)
        => UsesDeviceSampling && SamplingHead.CanAppend(graph) ? SamplingHead.Append(graph) : graph;

    /// <summary>Device placement and compile settings shared by sessions and batch decoders.</summary>
    /// <param name="memoryLimit">Bytes the primary device may hold, or null for the devices as configured.</param>
    /// <param name="contextLength">KV-cache rows per sequence.</param>
    /// <param name="rowBound">Upper bound of the <c>R</c> symbol (rows whose logits are read per step).</param>
    /// <param name="maxTokens">Rows per forward pass (default <see cref="TaskLoadOptions.MaxBatchTokens"/>).</param>
    /// <param name="runBound">Upper bound of the runs symbol (<see cref="WellKnown.RunSymbol"/>) of a multi-sequence graph; 0 leaves it unbounded.</param>
    private PlacementOptions PlacementFor(long? memoryLimit, int contextLength, long rowBound, long? maxTokens = null, long runBound = 0) => new()
    {
        Devices = DevicesWithLimit(memoryLimit),
        Fallback = _options.Fallback,
        ReservePerDevice = _options.ReservePerDevice ?? (memoryLimit is null ? DefaultReserve : 0),
        ReservePerSegment = _options.PlacementReservePerSegment(),
        Compile = new CompileOptions
        {
            MaxTokens = maxTokens ?? BatchTokens,
            ContextLength = contextLength,
            SymbolBounds = runBound > 0
                ? new Dictionary<string, long> { ["R"] = rowBound, [WellKnown.EncoderSymbol] = MaxSourceTokens(contextLength), [WellKnown.RunSymbol] = runBound }
                : new Dictionary<string, long> { ["R"] = rowBound, [WellKnown.EncoderSymbol] = MaxSourceTokens(contextLength) },
            DisabledFeatures = _options.CompileDisabledFeatures(),
            AllowReducedPrecision = _options.AllowReducedPrecision,
            MatrixPrecision = _options.CompileMatrixPrecision(),
            SegmentTiming = _options.SegmentTiming,
            ExactSingleRowActivations = _options.ExactSingleRowActivations,
            CacheFor = CacheFor,
            Progress = _statistics,
            CancellationToken = _cancellation.Token,
            SharedWeights = _sharedWeights,
            DiskExperts = DiskExperts,
        },
    };

    /// <summary>Longest source sequence of an encoder-decoder model: a context's length, at least a batch.</summary>
    private int MaxSourceTokens(int contextLength) => Math.Max(BatchTokens, contextLength);

    private void ReportReady(string graph) => new LoadProgressCounter(_statistics, LoadStage.Ready, 1, graph).Complete();

    /// <summary>
    /// Caps the first (primary) device's share of the model at <paramref name="memoryLimit"/> bytes (layers beyond it go to
    /// the fallback device or the load fails); other devices keep their own limits. Null = the devices as configured.
    /// </summary>
    private IReadOnlyList<DeviceSlot> DevicesWithLimit(long? memoryLimit)
    {
        if (memoryLimit is not { } limit || _options.Devices.Count == 0)
        {
            return [.. _options.Devices];
        }

        var d0 = _options.Devices[0];
        var first = new DeviceSlot { Device = d0.Device, Weight = d0.Weight, MemoryLimit = d0.MemoryLimit is { } m ? Math.Min(m, limit) : limit };
        return [first, .. _options.Devices.Skip(1)];
    }

    /// <summary>
    /// Device memory needed to serve this model with <paramref name="slots"/> concurrent sequences of
    /// <paramref name="contextLength"/> tokens (default the load option): weights + KV/recurrent state + activation bound.
    /// Computed from the graph alone; nothing is allocated on a device. For a masked-diffusion model: weights + the activations of a
    /// denoising pass over <paramref name="contextLength"/> rows (it has no per-sequence state).
    /// </summary>
    /// <param name="slots">Concurrent sequences.</param>
    /// <param name="contextLength">Context per sequence (default <see cref="TaskLoadOptions.ContextLength"/>).</param>
    /// <param name="kvCacheTokens">Paged KV cache of this many tokens shared by the slots (see <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>; null: the default, 0: contiguous).</param>
    /// <param name="stateSnapshots">Recurrent-state snapshots of a paged cache (see <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>; null: the default).</param>
    /// <param name="draftTokens">
    /// Speculative decoding (as <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>'s <c>draftTokens</c>): adds the rollback record states of the
    /// recurrent ops (<see cref="Graph.RecurrentRollback.RecordStateBytes"/>) and sizes the logits rows for verification.
    /// </param>
    /// <param name="draftHead">Also count the MTP draft head (<see cref="CreateMtpSpeculator"/>): its own weights (the ones it shares
    /// with the decoder are counted once), its KV cache and activations.</param>
    /// <param name="maxLogitsRows">Logits rows per step (default <paramref name="slots"/> · (<paramref name="draftTokens"/> + 1)).</param>
    /// <param name="mediaInput">
    /// Served with image input (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>'s <c>mediaInput</c>): the multimodal decode graph's activations plus the vision
    /// encoder (<see cref="EstimateVisionFootprint"/>).
    /// </param>
    /// <param name="windowSlots">Slots the window-sized caches' pool is sized for (see <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>; null: all).</param>
    public ModelFootprint EstimateFootprint(int slots = 1, int? contextLength = null, long? kvCacheTokens = null, int draftTokens = 0, bool draftHead = false,
        int? maxLogitsRows = null, int? stateSnapshots = null, bool mediaInput = false, int? windowSlots = null)
        => EstimateFootprint(slots, contextLength, kvCacheTokens, draftTokens, draftHead, maxLogitsRows, stateSnapshots, mediaInput, windowSlots, singleSlotSession: true);

    /// <summary>
    /// <see cref="EstimateFootprint(int, int?, long?, int, bool, int?, int?, bool, int?)"/> of the decoder
    /// <see cref="CreateBatchDecoder(int, int?, long?, int?, long?, int, int?, bool, bool, int?)"/> creates with the same
    /// <paramref name="singleSlotSession"/>: false counts one slot without drafts as a one-slot multi-sequence decoder with a paged pool of one
    /// context (the hosts' serving decoder, #714).
    /// </summary>
    internal ModelFootprint EstimateFootprint(int slots, int? contextLength, long? kvCacheTokens, int draftTokens, bool draftHead,
        int? maxLogitsRows, int? stateSnapshots, bool mediaInput, int? windowSlots, bool singleSlotSession)
    {
        if (mediaInput && SupportsMediaInput && !IsDiffusion)
        {
            var text = EstimateFootprint(slots, contextLength, kvCacheTokens, draftTokens, draftHead, maxLogitsRows, stateSnapshots, false, windowSlots, singleSlotSession);
            var vision = EstimateVisionFootprint();
            // The embedding rows of a step: [batch tokens, width] f32 (the multimodal graph's one extra activation of note).
            long width = Definition.Graph(WellKnown.DecodeMultimodalGraph).Inputs.FirstOrDefault(v => v.Input?.Role == InputRole.Embeddings)?.Shape[-1].Fixed ?? 0;
            return new ModelFootprint(text.WeightBytes + vision.WeightBytes, text.StateBytes, text.ActivationBytes + vision.ActivationBytes + BatchTokens * width * sizeof(float));
        }

        if (IsDiffusion)
        {
            // One denoising pass over up to the context's rows; no per-sequence state.
            return PlacementPlanner.Estimate(Definition.Graph(WellKnown.DenoiseGraph), new CompileOptions
            {
                MaxTokens = DiffusionContext(contextLength),
                ContextLength = 1,
                SymbolBounds = new Dictionary<string, long> { [WellKnown.SequenceSymbol] = Math.Max(1, slots) },
            }, 1, 0);
        }

        int ctx = contextLength ?? _options.ContextLength;
        var graph = Definition.Graph(WellKnown.DecodeGraph);
        // As CreateBatchDecoder: one slot without speculation (unless singleSlotSession is false), an encoder-decoder model or a graph without
        // a multi-sequence form is a session.
        bool multi = (slots > 1 || draftTokens > 0 || !singleSlotSession) && !IsEncoderDecoder && Graph.MultiSequence.IsSupported(graph, out _);
        kvCacheTokens ??= singleSlotSession || IsPagedKvDisabled ? DefaultKvCacheTokens(slots, ctx) : (long)Math.Max(1, slots) * ctx;
        long paged = multi && kvCacheTokens is > 0 ? PagedRows(kvCacheTokens.Value) : 0;
        long rows = maxLogitsRows ?? (long)slots * (Math.Max(0, draftTokens) + 1);
        long windowRows = paged > 0 && !IsWindowKvDisabled
            ? Serving.MultiSequenceDecoder.WindowCacheRows(graph, slots, BatchTokens, paged / Serving.MultiSequenceDecoder.DefaultKvBlockSize,
                margin: Serving.MultiSequenceDecoder.WindowKvMarginFor(draftTokens), windowSlots: windowSlots)
            : 0;
        if (!multi)
        {
            // Served by a single-sequence session (CreateSession), with window-sized caches where it uses them.
            return SessionFootprint(graph, ctx, BatchTokens, SessionLayout(graph, ctx, BatchTokens));
        }

        var fp = PlacementPlanner.Estimate(graph, new CompileOptions
        {
            MaxTokens = BatchTokens,
            ContextLength = ctx,
            SymbolBounds = new Dictionary<string, long> { ["R"] = Math.Min(rows, BatchTokens) },
        }, slots, paged, windowRows);
        if (paged > 0)
        {
            fp = fp with { StateBytes = fp.StateBytes + RecurrentStateBytesPerSlot * (stateSnapshots ?? DefaultStateSnapshots(slots, paged)) };
        }

        if (draftTokens <= 0)
        {
            return fp;
        }

        long records = Graph.RecurrentRollback.RecordStateBytes(graph, slots, draftTokens + 1);
        fp = fp with { StateBytes = fp.StateBytes + records };
        if (!draftHead || !HasDraftHead)
        {
            return fp;
        }

        // The head (see CreateMtpSpeculator): its paged cache runs a block per slot ahead of the decoder's; the embedding and LM
        // head are the decoder's buffers (shared weights), so only its own weights count.
        var head = Definition.Graph(WellKnown.DraftGraph);
        long headPaged = paged > 0 ? PagedRows(kvCacheTokens!.Value + (long)slots * (draftTokens + Serving.MultiSequenceDecoder.DefaultKvBlockSize)) : 0;
        var headFp = PlacementPlanner.Estimate(head, new CompileOptions
        {
            MaxTokens = BatchTokens,
            ContextLength = ctx,
            // A block drafter reads the logits of its whole block.
            SymbolBounds = new Dictionary<string, long> { ["R"] = Definition.Property(WellKnown.DraftBlockSize, 0) > 0 ? (long)slots * (draftTokens + 1) : slots },
        }, slots, headPaged);
        var decoderSources = WeightsOf(graph).Select(w => w.Source).ToHashSet(ReferenceEqualityComparer.Instance);
        long shared = WeightsOf(head).Where(w => decoderSources.Contains(w.Source)).DistinctBy(w => w.Source, ReferenceEqualityComparer.Instance).Sum(w => w.ByteSize);
        return new ModelFootprint(fp.WeightBytes + headFp.WeightBytes - shared, fp.StateBytes + headFp.StateBytes, fp.ActivationBytes + headFp.ActivationBytes);
    }

    /// <summary>
    /// Device memory of a single-sequence session (<see cref="CreateSession(string, long?)"/>) over the decode graph <paramref name="decode"/>,
    /// computed from the graph alone: what <see cref="M:Sharplight.Llm.LlmModel.EstimateFootprint(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Boolean,System.Nullable{System.Int32},System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> gives for one slot without speculation. With
    /// <paramref name="windowKv"/> the caches only sliding-window attention reads are the session's window-sized rings where it uses them
    /// (<see cref="DeviceFeatures.WindowKv"/>), so a sliding-window model (Gemma 4, gpt-oss) needs much less state than its plain graph,
    /// which keeps a row per position in every cache. The activation bound is the session's: it reads the logits of a pass's last row only.
    /// </summary>
    /// <param name="decode">The decode graph.</param>
    /// <param name="contextLength">Context of the session.</param>
    /// <param name="batchTokens">Rows of a prompt pass (<see cref="TaskLoadOptions.MaxBatchTokens"/>).</param>
    /// <param name="windowKv">Size the window layers' caches as the session's rings (false: a row per position, as with the feature disabled).</param>
    public static ModelFootprint EstimateSessionFootprint(ComputeGraph decode, int contextLength, int batchTokens, bool windowKv = true)
    {
        ArgumentNullException.ThrowIfNull(decode);
        int ctx = Math.Max(1, contextLength);
        int rows = Math.Max(1, batchTokens);
        var layout = windowKv && decode.TryInput(InputRole.EncoderOutput) is null
            ? SessionKvLayout.For(decode, ctx, rows, Serving.MultiSequenceDecoder.DefaultKvBlockSize)
            : null;
        return SessionFootprint(decode, ctx, rows, layout);
    }

    /// <summary>
    /// The footprint of a session compiled as <see cref="CreateSession(SessionKvLayout?, string, long?, int?, bool)"/> compiles it: passes of up to
    /// <paramref name="batchTokens"/> rows, one logits row (InferenceSession binds R = 1; at a batch's rows the logits of a 262K vocabulary
    /// alone are 512 MiB, four times that in the activation bound), the encoder rows of an encoder-decoder model up to a context, and the
    /// one-slot paged caches of <paramref name="layout"/> when it is set.
    /// </summary>
    private static ModelFootprint SessionFootprint(ComputeGraph graph, int contextLength, int batchTokens, SessionKvLayout? layout)
        => PlacementPlanner.Estimate(graph, new CompileOptions
        {
            MaxTokens = batchTokens,
            ContextLength = contextLength,
            SymbolBounds = new Dictionary<string, long> { ["R"] = 1, [WellKnown.EncoderSymbol] = Math.Max(batchTokens, contextLength) },
        }, 1, layout?.CacheRows ?? 0, layout?.WindowRows ?? 0);

    private static IEnumerable<WeightInfo> WeightsOf(ComputeGraph graph)
        => graph.Nodes.SelectMany(n => n.Inputs).Select(v => v.Weight).OfType<WeightInfo>().Distinct();

    /// <summary>Cache rows of a paged KV cache of <paramref name="tokens"/> tokens (whole blocks).</summary>
    private static long PagedRows(long tokens)
    {
        long b = Serving.MultiSequenceDecoder.DefaultKvBlockSize;
        return (tokens + b - 1) / b * b;
    }

    /// <summary>
    /// True when the model's decoder takes media embedding rows (a <see cref="WellKnown.DecodeMultimodalGraph"/> next to its decode graph, with a
    /// vision or audio tower producing them): <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> can then serve image and audio requests batched with text ones.
    /// </summary>
    public bool SupportsMediaInput => Definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph) && Definition.Graphs.ContainsKey(WellKnown.DecodeGraph);

    /// <summary>
    /// Device memory of the vision encoder (<see cref="CreateVisionEncoder"/>) for images of up to the load option's image tokens: its weights and
    /// activations; zero when the model has no vision tower.
    /// </summary>
    public ModelFootprint EstimateVisionFootprint()
    {
        if (!SupportsImages || VisionParameters.Of(Definition) is not { } p)
        {
            return default;
        }

        int maxTokens = VisionEncoder.TokenBound(p, _options.ImageTokens, out _);
        var options = p.Sam is not null
            ? new CompileOptions { MaxTokens = 1, ContextLength = 1 }
            : new CompileOptions
            {
                MaxTokens = maxTokens * p.MergeUnit,
                ContextLength = 1,
                SymbolBounds = new Dictionary<string, long>
                {
                    [VisionParameters.PatchSymbol] = maxTokens * p.MergeUnit,
                    [VisionParameters.MergedSymbol] = maxTokens,
                    [VisionParameters.OutputSymbol] = 2L * maxTokens + 2,
                    [VisionParameters.TrunkSymbol] = (long)maxTokens * p.MergeUnit + maxTokens,
                    [VisionParameters.VitMergedSymbol] = (long)maxTokens * p.MergeUnit / 4,
                },
            };
        var fp = PlacementPlanner.Estimate(Definition.Graph(WellKnown.VisionEncodeGraph), options, 1, 0);
        if (p.Sam is not null && Definition.Graphs.TryGetValue(SamParameters.TileGraph, out var tile))
        {
            var tileFp = PlacementPlanner.Estimate(tile, options, 1, 0);
            fp = new ModelFootprint(fp.WeightBytes + tileFp.WeightBytes, fp.StateBytes, Math.Max(fp.ActivationBytes, tileFp.ActivationBytes));
        }

        return fp;
    }

    /// <summary>True when the model has a vision tower (loaded from a file containing one, or together with a "mmproj" auxiliary file).</summary>
    public bool SupportsImages => Definition.Graphs.ContainsKey(WellKnown.VisionEncodeGraph);

    /// <summary>
    /// Compiles the vision encoder onto the configured devices. The returned encoder turns <see cref="ImageInput"/>s into
    /// embeddings; pass it to a <see cref="Generator"/> (with a session created on <see cref="WellKnown.DecodeMultimodalGraph"/>).
    /// </summary>
    public VisionEncoder CreateVisionEncoder()
    {
        var sw = Stopwatch.StartNew();
        Architectures.TryFindMultimodal(Definition.Architecture, out var multimodal);
        var enc = VisionEncoder.Create(Definition, [.. _options.Devices], _options.Fallback, _options.ImageTokens,
            _options.CompileDisabledFeatures(), CacheFor, multimodal, _options.CompileMatrixPrecision(), _cancellation.Token);
        _options.Log?.Invoke($"Compiled '{WellKnown.VisionEncodeGraph}' (up to {enc.MaxPatches / enc.Parameters.MergeUnit} image tokens) in {sw.ElapsedMilliseconds} ms\n{enc.Compiled.Plan.Describe()}");
        return enc;
    }

    /// <summary>
    /// True when the model takes chat audio input: a language model with MiniCPM-o's audio tower (loaded together with the audio GGUF as the
    /// <see cref="AuxiliaryRoles.Audio"/> auxiliary file, or from a package saved from such a pair) or Gemma 4 unified's encoder-free one (the <c>gemma4ua</c>
    /// half of Google's QAT mmproj, loaded as the <see cref="AuxiliaryRoles.Mmproj"/> file). Speech recognizers built on an audio language
    /// model (Qwen3-ASR) are not: they load as speech-recognition models.
    /// </summary>
    public bool SupportsAudio => Definition.Description is null && Definition.Graphs.ContainsKey(ChunkedAudioTowerGraph.AudioEncodeGraph)
        && Definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph);

    /// <summary>Device memory of the audio tower (<see cref="CreateAudioPrompts"/>): its weights and activations; zero when the model takes no audio.</summary>
    public ModelFootprint EstimateAudioFootprint()
    {
        if (!SupportsAudio || AudioTowerParameters.From(DefinitionSource()) is not { } p)
        {
            return default;
        }

        var bounds = p.Tower switch
        {
            AudioTowerParameters.WaveformFrames => Speech.WaveformFramesAudioEncoder.SymbolBounds(p),
            AudioTowerParameters.ChunkedWhisper => Speech.ChunkedWhisperAudioEncoder.SymbolBounds(p),
            _ => Speech.PooledWhisperAudioEncoder.SymbolBounds(p),
        };
        int maxTokens = p.Tower == AudioTowerParameters.ChunkedWhisper ? (int)bounds[WellKnown.AudioFrameSymbol] : p.WindowFrames;
        return PlacementPlanner.Estimate(Definition.Graph(ChunkedAudioTowerGraph.AudioEncodeGraph),
            new CompileOptions { MaxTokens = maxTokens, ContextLength = 1, SymbolBounds = bounds }, 1, 0);
    }

    /// <summary>
    /// Compiles the audio tower onto the configured devices and returns the audio prompt builder over it (<see cref="Serving.AudioPrompts"/>), which the
    /// <see cref="Serving.InferenceEngine"/> runs as the media encoder of audio requests.
    /// </summary>
    /// <exception cref="NotSupportedException">The model takes no audio (<see cref="SupportsAudio"/>).</exception>
    public Serving.AudioPrompts CreateAudioPrompts()
    {
        if (!SupportsAudio)
        {
            throw new NotSupportedException($"This model takes no audio input (for MiniCPM-o GGUFs pass the audio tower file as the \"{AuxiliaryRoles.Audio}\" auxiliary file).");
        }

        var sw = Stopwatch.StartNew();
        var src = DefinitionSource();
        var placement = new PlacementOptions
        {
            Devices = [.. _options.Devices],
            Fallback = _options.Fallback,
            Compile = new CompileOptions
            {
                DisabledFeatures = _options.CompileDisabledFeatures(),
                MatrixPrecision = _options.CompileMatrixPrecision(),
                CacheFor = CacheFor,
                CancellationToken = _cancellation.Token,
            },
        };
        Speech.IChatAudioEncoder encoder = AudioTowerParameters.From(src)?.Tower switch
        {
            AudioTowerParameters.WaveformFrames => Speech.WaveformFramesAudioEncoder.Create(Definition, placement),
            AudioTowerParameters.ChunkedWhisper => Speech.ChunkedWhisperAudioEncoder.Create(Definition, placement),
            _ => Speech.PooledWhisperAudioEncoder.Create(Definition, placement),
        };
        try
        {
            _options.Log?.Invoke($"Compiled '{ChunkedAudioTowerGraph.AudioEncodeGraph}' in {sw.ElapsedMilliseconds} ms");
            return new Serving.AudioPrompts(encoder, Tokenizer, ownsEncoder: true, Serving.AudioPromptLayout.From(src));
        }
        catch
        {
            encoder.Dispose();
            throw;
        }
    }

    /// <summary>The definition's metadata, weights and attachments as a source (for parameter readers that take one).</summary>
    private ModelSource DefinitionSource() => new()
    {
        Format = "definition",
        Architecture = Definition.Architecture,
        Metadata = Definition.SourceMetadata,
        Weights = Definition.Weights,
        Attachments = Definition.Attachments,
    };

    /// <summary>The device's recording cache, seeded from the matching artifact sets stored in the model file.</summary>
    private ICompilationCache? CacheFor(IComputeDevice device) => _artifacts.For(device);

    /// <summary>
    /// The portable code of every graph compiled so far (call after <see cref="CreateSession(string, long?)"/>): the code tier of each device's profile
    /// (<see cref="ArtifactTiers.Code"/>, e.g. SPIR-V). Store it with the model source (e.g. Sharplight.Package's <c>ModelPackage.Save</c> or
    /// <c>ModelPackage.AddArtifacts</c>) so later loads skip kernel generation; add device code with
    /// <see cref="CompilationArtifacts.CompileDeviceCodeAsync"/> of <see cref="Artifacts"/>.
    /// </summary>
    /// <param name="tiers">Only sets of these tiers (<see cref="ArtifactTiers"/>), or <see langword="null"/> for all.</param>
    public IReadOnlyList<CompilationCache> ExportCompilation(IReadOnlySet<string>? tiers = null) => _artifacts.Export(tiers);

    /// <summary>
    /// The compilation artifacts of the model: seeded from the sets stored with it, recording everything its graphs compile (see
    /// <see cref="ExportCompilation"/>).
    /// </summary>
    public CompilationArtifacts Artifacts => _artifacts;

    /// <summary>Releases the weight memory (mapped files, host buffers). Sessions and decoders created from the model must be disposed first.</summary>
    public void Dispose()
    {
        _cancellation.Dispose();
        if (_ownsDiskExperts && _diskExperts.IsValueCreated)
        {
            _diskExperts.Value?.Dispose();
        }

        if (!_ownsDefinition)
        {
            return;
        }

        foreach (var r in Definition.OwnedResources)
        {
            r.Dispose();
        }
    }
}
