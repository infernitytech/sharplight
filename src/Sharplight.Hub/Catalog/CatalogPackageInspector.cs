using System.Globalization;
using Sharplight.Graph;
using Sharplight.Embeddings;
using Sharplight.Llm;
using Sharplight.ModelFeed;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Hub.Catalog;

/// <summary>
/// Opens a built package with the engine's reader (no weights are loaded) and reads what the manifest of a catalog variant needs
/// (<see cref="CatalogManifestFactory"/>): the model, the weight bytes per type and, for decoders, the measured per-slot state and routed experts,
/// for text embedders and rerankers the activations of their packed graph at the longest input (#2722).
/// The model feed's tool and Sharplight Server's verified-catalog installs use it, so both describe a package the same way.
/// </summary>
public static class CatalogPackageInspector
{
    /// <summary>The context length the default memory figure is given for (the engine's default load context).</summary>
    public const int DefaultContextTokens = PrecompileOptions.DefaultContextLength;

    /// <summary>Prefill batch the activation estimate assumes (tokens).</summary>
    private const int PrefillTokens = 512;

    private static readonly string[] ContextKeys = ["context_length", "max_position_embeddings", "n_ctx_train", "max_context", "n_text_ctx"];

    /// <summary>Inspects <paramref name="path"/>.</summary>
    /// <param name="path">The <c>.slm</c> file.</param>
    /// <returns>The inspection.</returns>
    /// <exception cref="InvalidDataException">The file is not a readable package.</exception>
    public static CatalogPackageInspection Inspect(string path) => Inspect(path, null);

    /// <summary>
    /// Inspects <paramref name="path"/> as a package serving <paramref name="tasks"/>: a text embedder or reranker (the <c>embedding</c> / <c>rerank</c>
    /// task, else the description's kind) gets the activations of its packed graph (<see cref="CatalogPackageInspection.Encoder"/>, #2722) instead of a
    /// decoder's state — packages rarely describe their kind, and a decoder embedder (Qwen3-Embedding) also carries a decode graph it never runs as one.
    /// </summary>
    /// <param name="path">The <c>.slm</c> file.</param>
    /// <param name="tasks">The package's tasks (<see cref="PackageTasks"/>; the catalog entry's, an installed package's), or <see langword="null"/>.</param>
    /// <returns>The inspection.</returns>
    /// <exception cref="InvalidDataException">The file is not a readable package.</exception>
    public static CatalogPackageInspection Inspect(string path, IEnumerable<string>? tasks)
    {
        var info = Sharplight.Package.ModelPackage.Inspect(path);
        var definition = info.Definition;
        var properties = definition.Properties.Concat(definition.Metadata).ToList();
        var parameters = info.ParameterCount;
        var template = properties.Any(property => property.Key.Contains("chat_template", StringComparison.OrdinalIgnoreCase));
        var contextLength = ContextLength(properties);
        var types = info.Weights.GroupBy(weight => weight.Type.Name, StringComparer.OrdinalIgnoreCase)
            .Select(group => KeyValuePair.Create(group.Key.ToLowerInvariant(), group.Sum(weight => weight.ByteSize)))
            .OrderByDescending(pair => pair.Value)
            .ThenBy(pair => pair.Key, StringComparer.Ordinal)
            .ToList();
        var inspection = new CatalogPackageInspection(
            string.IsNullOrWhiteSpace(definition.Name) ? Path.GetFileNameWithoutExtension(path) : definition.Name,
            definition.HasDescription ? definition.Description.Kind : "text-generation",
            string.IsNullOrWhiteSpace(definition.Architecture) ? null : definition.Architecture,
            contextLength,
            parameters,
            info.WeightBytes,
            info.Version,
            template)
        {
            WeightTypes = types,
            HasVisionTower = definition.Graphs.Any(graph => graph.Name == WellKnown.VisionEncodeGraph),
            HasAudioTower = definition.Graphs.Any(graph => graph.Name == Architectures.ChunkedAudioTowerGraph.AudioEncodeGraph),
        };
        if (EncoderKind(tasks, inspection.Kind) is { } kind && definition.Graphs.Any(graph => graph.Name == EncoderGraph(kind)))
        {
            return WithDefinition(path, inspection, full => inspection with
            {
                Encoder = MeasureEncoder(full, kind),
                EmbeddingDimensions = kind == ModelKinds.TextEmbedding ? EmbeddingWidth(full) : null,
            });
        }

        return definition.Graphs.Any(graph => graph.Name == WellKnown.DecodeGraph)
            ? WithDefinition(path, inspection, full => full.Graphs.TryGetValue(WellKnown.DecodeGraph, out var decode)
                ? inspection with { Context = Measure(decode, contextLength ?? DefaultContextTokens), Experts = MeasureExperts(decode), Media = MeasureMedia(full) }
                : inspection)
            : inspection;
    }

    /// <summary>
    /// The packed graph's activations of a text embedder (<c>embed</c>) or reranker (<c>classify</c>) as the engine loads it with the kind's defaults
    /// (<see cref="TaskLoadOptions.ForKind"/>, #2722): the graph is compiled for the batch tokens, or for the model's longest input when longer
    /// (<c>EncoderLoadDefaults.ResolveSequenceLength</c> / <c>PassRows</c>, #2707); both passes are estimated (PlacementPlanner, no device), so the
    /// growth per token gives the activations of a shorter longest input.
    /// </summary>
    /// <param name="definition">The model's full definition.</param>
    /// <param name="kind">The model kind (<see cref="ModelKinds.TextEmbedding"/> or <see cref="ModelKinds.TextReranking"/>).</param>
    /// <param name="options">Load options in place of the kind's defaults (their <see cref="TaskLoadOptions.MaxBatchTokens"/> / <see cref="TaskLoadOptions.MaxSequenceLength"/>), or <see langword="null"/>.</param>
    /// <returns>The figures, or <see langword="null"/> for other kinds and models without the graph.</returns>
    public static PackageEncoderMemory? MeasureEncoder(ModelDefinition definition, string kind, TaskLoadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (EncoderGraph(kind) is not { } name || !definition.Graphs.TryGetValue(name, out var graph))
        {
            return null;
        }

        options ??= TaskLoadOptions.ForKind(kind);
        int longest = EncoderLoadDefaults.ResolveSequenceLength(definition, options);
        int batch = options.MaxBatchTokens;
        int rows = EncoderLoadDefaults.PassRows(options, longest);
        long atBatch = PassActivations(graph, batch);
        return new PackageEncoderMemory(batch, atBatch, longest, rows == batch ? atBatch : PassActivations(graph, rows));
    }

    /// <summary>
    /// The length of the vectors the text embedder of <paramref name="definition"/> returns: the last dimension of its <c>embed</c> graph's
    /// <c>embeddings</c> output, as <c>TextEmbedderClient.Dimensions</c> (#2971).
    /// </summary>
    /// <param name="definition">The model's full definition.</param>
    /// <returns>The width, or <see langword="null"/> without the graph, the output or a fixed width.</returns>
    public static int? EmbeddingWidth(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        return definition.Graphs.TryGetValue(WellKnown.EmbedGraph, out var graph)
            && graph.Outputs.TryGetValue(WellKnown.EmbeddingsOutput, out var output)
            && output.Shape.Rank > 0 && !output.Shape[-1].IsSymbolic && output.Shape[-1].Fixed is > 0 and <= int.MaxValue
            ? (int)output.Shape[-1].Fixed
            : null;
    }

    // The packed graph of TextEmbedderClient.Compile: rows tokens over up to MaxBatchSequences sequences, no context.
    private static long PassActivations(ComputeGraph graph, int rows) =>
        PlacementPlanner.Estimate(graph, new CompileOptions
        {
            MaxTokens = rows,
            ContextLength = 1,
            SymbolBounds = new Dictionary<string, long> { [WellKnown.SequenceSymbol] = TextEmbedderClient.MaxBatchSequences },
        }).ActivationBytes;

    // The encoder kind of a package: from its tasks (chat / completion: a decoder), else from its description's kind.
    private static string? EncoderKind(IEnumerable<string>? tasks, string kind)
    {
        var list = tasks?.ToList() ?? [];
        bool Has(string task) => list.Contains(task, StringComparer.OrdinalIgnoreCase);
        return Has(PackageTasks.Chat) || Has(PackageTasks.Completion) ? null
            : Has(PackageTasks.Rerank) ? ModelKinds.TextReranking
            : Has(PackageTasks.Embedding) ? ModelKinds.TextEmbedding
            : EncoderGraph(kind) is null ? null : kind;
    }

    private static string? EncoderGraph(string kind) => kind switch
    {
        ModelKinds.TextEmbedding => WellKnown.EmbedGraph,
        ModelKinds.TextReranking => WellKnown.ClassifyGraph,
        _ => null,
    };

    // Opens the full definition (weights stay in the file) to size its graphs.
    private static CatalogPackageInspection WithDefinition(string path, CatalogPackageInspection inspection, Func<ModelDefinition, CatalogPackageInspection> measure)
    {
        var source = new ModelPackageImporter().Open(path);
        try
        {
            return source.Definition is { } full ? measure(full) : inspection;
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    /// <summary>
    /// Measures the per-slot state of <paramref name="decode"/> as the single-sequence session holds it (<see cref="LlmModel.EstimateSessionFootprint"/>:
    /// the caches only sliding-window attention reads are window-sized rings, not a row per position): exactly at the default and the
    /// maximum context, and the growth per token between half the maximum and the maximum (where the rings are in use), so
    /// state + per-token · context is exact at long contexts and an upper bound at short ones. The activation estimate is the session's
    /// for a prompt batch at the default context (one logits row).
    /// </summary>
    /// <param name="decode">The decode graph.</param>
    /// <param name="maxTokens">The model's maximum context.</param>
    /// <returns>The figures, or <see langword="null"/> when the graph has no state.</returns>
    public static PackageContextMemory? Measure(ComputeGraph decode, int maxTokens)
    {
        ArgumentNullException.ThrowIfNull(decode);
        int max = Math.Max(maxTokens, 2);
        int defaultTokens = Math.Min(DefaultContextTokens, max);
        int half = max / 2;
        long atMax = StateBytes(decode, max);
        if (atMax <= 0)
        {
            return null;
        }

        long atHalf = StateBytes(decode, half);
        long perToken = Math.Max(0, (atMax - atHalf) / Math.Max(1, max - half));
        long fixedBytes = Math.Max(0, atMax - (perToken * max));
        long activations = LlmModel.EstimateSessionFootprint(decode, defaultTokens, PrefillTokens).ActivationBytes;
        return new PackageContextMemory(perToken, fixedBytes, defaultTokens, StateBytes(decode, defaultTokens), max, atMax, activations);
    }

    /// <summary>
    /// The media towers' workspace of a chat model whose decoder takes media rows (a multimodal decode graph beside its decode graph, #2758), as the engine
    /// loads it with image and audio input on and the default image token budget: the vision encoder's and the audio tower's activations
    /// (<c>LlmModel.EstimateVisionFootprint</c> / <c>EstimateAudioFootprint</c>, which <c>ChatEngineBuilder.MediaFootprint</c> counts once per engine) and
    /// the multimodal decode graph's media embedding rows of a prompt pass (<c>LlmModel.MediaRowBytes</c>). Gemma 4 E4B QAT and Ministral 3 3B were
    /// resident 16.6 % / 15.2 % above manifests that left them out.
    /// </summary>
    /// <param name="definition">The model's full definition.</param>
    /// <returns>The figures, or <see langword="null"/> when the decoder takes no media rows or the towers need no workspace.</returns>
    public static PackageMediaMemory? MeasureMedia(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (!definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph) || !definition.Graphs.ContainsKey(WellKnown.DecodeGraph))
        {
            return null;
        }

        long vision = LlmModel.EstimateVisionFootprint(definition, null).ActivationBytes;
        long audio = LlmModel.EstimateAudioFootprint(definition).ActivationBytes;
        if (vision <= 0 && audio <= 0)
        {
            return null;
        }

        return new PackageMediaMemory(vision, audio, LlmModel.MediaRowBytesOf(definition, PrefillTokens)) { VisionGrowth = MeasureVisionGrowth(definition, vision) };
    }

    /// <summary>
    /// The image token budget the vision activations are measured at beside the engine's default (#2985): the secant between the two sizes a budget up to
    /// it (Sharplight Server nodes: 2,560) without undercounting an encoder whose attention grows faster than linearly.
    /// </summary>
    public const int ImageTokensProbe = 4096;

    // The vision encoder's activations per token of the image budget (#2985): measured at the default bound and at ImageTokensProbe.
    private static (int Tokens, int MinTokens, long BytesPerToken)? MeasureVisionGrowth(ModelDefinition definition, long atDefault)
    {
        if (atDefault <= 0 || LlmModel.VisionTokenBound(definition, null) is not { } tokens
            || LlmModel.VisionTokenBound(definition, new ImageTokenLimits(null, ImageTokensProbe)) is not { } probe || probe <= tokens)
        {
            return null;
        }

        long atProbe = LlmModel.EstimateVisionFootprint(definition, new ImageTokenLimits(null, ImageTokensProbe)).ActivationBytes;
        long perToken = (Math.Max(0, atProbe - atDefault) + probe - tokens - 1) / (probe - tokens);
        int minTokens = LlmModel.VisionTokenBound(definition, new ImageTokenLimits(null, 1)) ?? 0;
        return perToken > 0 ? (tokens, minTokens, perToken) : null;
    }

    /// <summary>
    /// The routed experts of <paramref name="decode"/>: every expert-indexed product (<c>MatMulId</c>) over a bank with more experts than a row
    /// selects (the engine's rule for experts that can stay on disk; banks every row runs through, such as shared experts, do not count), each
    /// bank once, with the bytes of the experts a token selects from it.
    /// </summary>
    /// <param name="decode">The decode graph.</param>
    /// <returns>The figures, or <see langword="null"/> when the graph has no routed experts.</returns>
    public static PackageExpertMemory? MeasureExperts(ComputeGraph decode)
    {
        ArgumentNullException.ThrowIfNull(decode);
        long bytes = 0;
        long perToken = 0;
        var seen = new HashSet<WeightInfo>();
        foreach (var node in decode.Nodes)
        {
            if (node.Op.Name == "MatMulId" && node.Inputs.Length == 3 && node.Inputs[1].Weight is { } weight && weight.Shape.Rank == 3 && !weight.Shape[0].IsSymbolic
                && node.Inputs[2].Shape is { Rank: 2 } ids && !ids[1].IsSymbolic && weight.Shape[0].Fixed > ids[1].Fixed && seen.Add(weight))
            {
                bytes += weight.ByteSize;
                perToken += weight.ByteSize / weight.Shape[0].Fixed * ids[1].Fixed;
            }
        }

        return bytes > 0 ? new PackageExpertMemory(bytes, perToken) : null;
    }

    // The session's rings hold a prompt batch beyond the window, so the state is sized for the prefill batch the activations assume.
    private static long StateBytes(ComputeGraph decode, int context) =>
        LlmModel.EstimateSessionFootprint(decode, context, PrefillTokens).StateBytes;

    private static int? ContextLength(IEnumerable<KeyValuePair<string, object>> properties)
    {
        foreach (var (key, value) in properties)
        {
            if (ContextKeys.Any(candidate => key.EndsWith(candidate, StringComparison.OrdinalIgnoreCase))
                && long.TryParse(Convert.ToString(value, CultureInfo.InvariantCulture), NumberStyles.Integer, CultureInfo.InvariantCulture, out var length)
                && length is > 0 and <= int.MaxValue)
            {
                return (int)length;
            }
        }

        return null;
    }
}
