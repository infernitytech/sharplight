using System.Diagnostics;
using Sharplight.Embeddings;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Package;

/// <summary>
/// The <see cref="CompilationWorkload"/> of a package: compiles every graph the way the loaders compile it, so the recorded kernels are
/// the ones a later load asks for: language models through <see cref="LlmModel"/> (decode, decode_multimodal, vision_encode and, with
/// <see cref="PrecompileOptions.Slots"/> above 1, the serving batch decoder), packed-sequence graphs through the text embedder
/// (embed) and reranker (classify) clients, the graphs of every component of a model with a <see cref="ModelDescription"/> (speech,
/// image generation, ...), and other graphs (e.g. ONNX models) as a <see cref="CompiledModel"/> with the given symbol bounds plus the
/// component's default bounds.
/// </summary>
/// <remarks>
/// <c>decode_embeddings</c> (the decoder trunk fed with embeddings instead of token ids) is not compiled: no loader compiles it
/// (multimodal prompts use <c>decode_multimodal</c>), so its kernels would never be asked for.
/// </remarks>
/// <param name="packagePath">The package.</param>
/// <param name="definition">The package's model definition.</param>
/// <param name="options">How to compile.</param>
internal sealed class ModelCompilation(string packagePath, ModelDefinition definition, PrecompileOptions options)
{
    private const string MissingBoundPrefix = "No bound";

    /// <summary>
    /// Speculating sequences per step that a multi-slot speculative decoder is precompiled for: the default of Sharplight Server's
    /// batching engine (its <c>EngineOptions.SpeculationMaxBatch</c>), so a package precompiled here matches the decoder the server builds.
    /// </summary>
    private const int ServerSpeculationMaxBatch = 16;

    /// <summary>Opens packages only: their definitions are prebuilt, so no architecture is needed. Immutable.</summary>
    private static readonly ModelLoader s_packageLoader = new(new ModelImporterCatalog([new ModelPackageImporter()]), new ArchitectureCatalog([]));

    /// <summary>The workload delegate.</summary>
    public CompilationWorkload Workload => Run;

    /// <summary>Compiles the package on <paramref name="device"/>, recording into <paramref name="artifacts"/>.</summary>
    /// <exception cref="MissingSymbolBoundException">A non-LLM graph has a symbolic dimension without a bound.</exception>
    public void Run(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        var stopwatch = Stopwatch.StartNew();
        options.Log?.Invoke($"Compiling {packagePath} for {device.Info}");
        if (definition.Description is { } description && description.Components.Any(c => c.Graphs.Count > 0))
        {
            CompileComponents(device, artifacts, description, cancellationToken);
        }
        else if (definition.Graphs.ContainsKey(WellKnown.DecodeGraph) || definition.Graphs.ContainsKey(WellKnown.EmbedGraph)
            || definition.Graphs.ContainsKey(WellKnown.ClassifyGraph) || definition.Graphs.ContainsKey(WellKnown.TokenClassifyGraph)
            || definition.Graphs.ContainsKey(WellKnown.ExtractEntitiesGraph) || definition.Graphs.ContainsKey(WellKnown.PredictMaskedGraph)
            || definition.Graphs.ContainsKey(WellKnown.PredictStructureGraph))
        {
            CompileLanguageModel(device, artifacts);
        }
        else
        {
            CompileGraphs(device, artifacts, definition.Graphs, new Dictionary<string, long>(), cancellationToken);
        }

        options.Log?.Invoke($"Compiled in {stopwatch.Elapsed.TotalMilliseconds:F0} ms");
    }

    private void CompileLanguageModel(IComputeDevice device, CompilationArtifacts artifacts)
    {
        IList<DeviceSlot> devices = [new DeviceSlot { Device = device }];
        if (definition.Graphs.ContainsKey(WellKnown.DecodeGraph))
        {
            using var model = new LlmModel(TaskModel.Load(s_packageLoader, packagePath, new LlmLoadOptions
            {
                Devices = devices,
                ContextLength = options.ContextLength,
                MaxBatchTokens = options.BatchTokens,
                Log = options.Log,
                Artifacts = artifacts,
            }));
            foreach (var graph in new[] { WellKnown.DecodeGraph, WellKnown.DecodeMultimodalGraph }.Where(definition.Graphs.ContainsKey))
            {
                using var session = model.CreateSession(graph);
            }

            if (model.SupportsImages)
            {
                using var encoder = model.CreateVisionEncoder();
            }

            // Sharplight Server's batching engine serves on a multi-sequence decoder, also with one slot (prefix caching, #714); the open
            // engine serves on the session compiled above.
            CompilePlan(options.Slots > 1
                ? model.PlanBatchDecoder(options.Slots, options.ContextLength, kvCacheTokens: options.KvCacheTokens)
                : model.PlanBatchDecoder(1, options.ContextLength, null, null, options.KvCacheTokens, 0, null, false, singleSlotSession: false));

            if (options.DraftTokens > 0)
            {
                CompileSpeculative(model);
            }
        }

        if (definition.Graphs.ContainsKey(WellKnown.EmbedGraph) || definition.Graphs.ContainsKey(WellKnown.ClassifyGraph)
            || definition.Graphs.ContainsKey(WellKnown.SparseEmbedGraph) || definition.Graphs.ContainsKey(WellKnown.TokenClassifyGraph)
            || definition.Graphs.ContainsKey(WellKnown.ExtractEntitiesGraph))
        {
            var load = new TaskLoadOptions { ModelPath = packagePath, Devices = devices, Log = options.Log, Artifacts = artifacts };
            EncoderLoadDefaults.Apply(load);
            using var model = TaskModel.Load(s_packageLoader, load);
            if (definition.Graphs.ContainsKey(WellKnown.EmbedGraph))
            {
                Optional(WellKnown.EmbedGraph, () => new TextEmbedderClient(model));
            }

            if (VisualDocumentEmbedderClient.IsVisual(definition))
            {
                Optional(WellKnown.VisionEncodeGraph, () => VisualDocumentEmbedderClient.CompileVision(model));
            }

            if (definition.Graphs.ContainsKey(WellKnown.ClassifyGraph))
            {
                Optional(WellKnown.ClassifyGraph, () => new TextRerankerClient(model));
            }

            if (definition.Graphs.ContainsKey(WellKnown.SparseEmbedGraph))
            {
                Optional(WellKnown.SparseEmbedGraph, () => new SparseEmbedderClient(model));
            }

            if (definition.Graphs.ContainsKey(WellKnown.TokenClassifyGraph))
            {
                Optional(WellKnown.TokenClassifyGraph, () => new Classification.TokenClassifierClient(model));
            }

            if (definition.Graphs.ContainsKey(WellKnown.ExtractEntitiesGraph))
            {
                Optional(WellKnown.ExtractEntitiesGraph, () => new Classification.EntityExtractorClient(model));
            }

            if (definition.Graphs.ContainsKey(WellKnown.PredictMaskedGraph))
            {
                Optional(WellKnown.PredictMaskedGraph, () => new Bio.BioSequenceModelClient(model));
            }

            if (definition.Graphs.ContainsKey(WellKnown.PredictStructureGraph))
            {
                Optional(WellKnown.PredictStructureGraph, () => new Bio.ProteinStructurePredictorClient(model));
            }
        }
    }

    /// <summary>
    /// The decoders speculative decoding compiles in Sharplight Server's batching engine, sized as it sizes them: the one-slot decoder and
    /// draft head, and with several slots logits rows for the slots plus the drafts of up to <see cref="ServerSpeculationMaxBatch"/>
    /// speculating sequences.
    /// </summary>
    private void CompileSpeculative(LlmModel model)
    {
        int k = options.DraftTokens;
        CompilePlan(model.PlanBatchDecoder(1, options.ContextLength, maxLogitsRows: k + 1, draftTokens: k));
        if (model.HasDraftHead)
        {
            CompilePlan(model.PlanDraftHead(1, k, options.ContextLength).Decoder);
        }

        if (options.Slots > 1)
        {
            int speculating = Math.Min(options.Slots, ServerSpeculationMaxBatch);
            CompilePlan(model.PlanBatchDecoder(options.Slots, options.ContextLength, maxLogitsRows: options.Slots + (speculating * k),
                kvCacheTokens: options.KvCacheTokens, draftTokens: k));
            if (model.HasDraftHead)
            {
                CompilePlan(model.PlanDraftHead(options.Slots, k, options.ContextLength, options.KvCacheTokens).Decoder);
            }
        }
    }

    /// <summary>Compiles a planned multi-sequence decoder into the artifacts and releases it (nothing when the model has none).</summary>
    private static void CompilePlan(Llm.Serving.MultiSequenceDecoderSpec? spec)
    {
        if (spec is not null)
        {
            Llm.Serving.MultiSequenceCompilation.Compile(spec).Dispose();
        }
    }

    /// <summary>Compiles a graph whose loader may reject this model (e.g. a reranker without "yes"/"no" tokens): reported, not fatal.</summary>
    private void Optional(string graph, Func<IDisposable> load)
    {
        try
        {
            load().Dispose();
        }
        catch (NotSupportedException error)
        {
            options.Log?.Invoke($"Skipped '{graph}': {error.Message}");
        }
    }

    /// <summary>
    /// Compiles the graphs of every component of a described model (<see cref="ModelDescription"/>), each with the given bounds plus the
    /// component's own default bounds (<see cref="ModelComponent.SymbolBounds"/>), so a multi-component model stores the kernels of all
    /// its parts. The kernels of all components go into the same artifact sets (entries are content addressed).
    /// </summary>
    private void CompileComponents(IComputeDevice device, CompilationArtifacts artifacts, ModelDescription description, CancellationToken cancellationToken)
    {
        foreach (var component in description.Components.Where(c => c.Graphs.Count > 0))
        {
            options.Log?.Invoke($"Component '{component.Role}': {string.Join(", ", component.Graphs)}");
            var graphs = component.Graphs.ToDictionary(name => name, definition.Graph, StringComparer.Ordinal);
            CompileGraphs(device, artifacts, graphs, component.SymbolBounds, cancellationToken);
        }
    }

    private void CompileGraphs(IComputeDevice device, CompilationArtifacts artifacts, IReadOnlyDictionary<string, ComputeGraph> graphs,
        IReadOnlyDictionary<string, long> componentBounds, CancellationToken cancellationToken)
    {
        var bounds = new Dictionary<string, long>(options.SymbolBounds, StringComparer.Ordinal);
        foreach (var (symbol, bound) in componentBounds)
        {
            bounds.TryAdd(symbol, bound);
        }

        foreach (var (symbol, bound) in options.DefaultSymbolBounds?.Invoke(definition) ?? new Dictionary<string, long>())
        {
            if (bounds.TryAdd(symbol, bound))
            {
                options.Log?.Invoke($"Dimension '{symbol}' bounded to {bound} (give a bound for the value the model will run with).");
            }
        }

        // A component's own row and context bounds replace the batch and context options, as TaskModel.CompileComponent does at load.
        long maxTokens = componentBounds.TryGetValue(WellKnown.TokenSymbol, out long rows) ? rows
            : options.BatchTokens > 0 ? options.BatchTokens : LlmModel.AutomaticMinBatchTokens;
        long contextLength = componentBounds.TryGetValue(WellKnown.ContextSymbol, out long context) ? context : options.ContextLength;
        bounds.Remove(WellKnown.TokenSymbol);
        bounds.Remove(WellKnown.ContextSymbol);
        var compileOptions = new CompileOptions
        {
            MaxTokens = maxTokens,
            ContextLength = contextLength,
            SymbolBounds = bounds,
            CacheFor = artifacts.For,
            Progress = options.Progress,
            CancellationToken = cancellationToken,
        };
        var fallback = device.Info.Kind == DeviceKind.Cpu ? null : options.FallbackDevice;
        foreach (var (name, graph) in graphs)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var stopwatch = Stopwatch.StartNew();
            using var compiled = Compile(name, graph, device, fallback, compileOptions);
            options.Log?.Invoke($"Compiled '{name}' in {stopwatch.ElapsedMilliseconds} ms ({compiled.Plan.Segments.Count} segment(s))");
        }
    }

    private static CompiledModel Compile(string name, ComputeGraph graph, IComputeDevice device, IComputeDevice? fallback, CompileOptions options)
    {
        try
        {
            return CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                // Data-dependent ops the device cannot run go to the fallback (the CPU), as when such models run.
                Fallback = fallback is null ? null : new DeviceSlot { Device = fallback },
                Compile = options,
            });
        }
        catch (InvalidOperationException error) when (error.Message.StartsWith(MissingBoundPrefix, StringComparison.Ordinal))
        {
            throw new MissingSymbolBoundException(name, error);
        }
    }
}
