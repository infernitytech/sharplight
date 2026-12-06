using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// Estimates load footprints with <see cref="LlmModel.EstimateFootprint"/> the way <see cref="Llm.Serving.Hosting.LlmChatModelLoader"/>
/// sizes a load (slots, context, MTP draft head and verification rows). Reading a model builds its graph without touching a device;
/// the last few models read are kept so that changing the context or slots re-estimates at once.
/// </summary>
/// <param name="loader">Reads the models.</param>
internal sealed class FootprintEstimator(ModelLoader loader) : IDisposable
{
    private const int CachedModels = 2;

    private readonly Lock _lock = new();

    /// <summary>Lets one header be read at a time (each copies its bytes and builds a graph: ~50 MB for a while).</summary>
    private readonly Lock _headerLock = new();
    private readonly List<(string Key, LlmModel Model)> _models = [];

    /// <summary>The footprint of loading <paramref name="request"/>.</summary>
    /// <param name="request">Model and settings.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    public ModelFootprint Estimate(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        lock (_lock)
        {
            return Footprint(Get(request, cancellationToken), request.Settings);
        }
    }

    /// <summary>
    /// The footprint of loading a GGUF model with <paramref name="settings"/> from the first bytes of its files (fetched before downloading
    /// it, <see cref="GgufImporter.OpenHeader(IReadOnlyList{ReadOnlyMemory{byte}}, string)"/>): the same as <see cref="Estimate"/> gives
    /// once the files are complete. The model is not kept.
    /// </summary>
    /// <param name="header">The first bytes of every shard, each covering its header and tensor table.</param>
    /// <param name="settings">The load settings.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    /// <exception cref="NotSupportedException">No importer mapping or architecture adapter handles the model.</exception>
    /// <exception cref="InvalidDataException">The bytes end within a header.</exception>
    public ModelFootprint EstimateHeader(IReadOnlyList<ReadOnlyMemory<byte>> header, LoadSettings settings, CancellationToken cancellationToken)
    {
        lock (_headerLock)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var source = GgufImporter.OpenHeader(header);
            using var model = new LlmModel(TaskModel.Load(loader, new ModelSourceSet { Primary = source }, Options(settings), cancellationToken));
            return Footprint(model, settings);
        }
    }

    /// <summary>
    /// Bytes of the routed experts' weights in the decode graph (the per-expert weight tables of a mixture-of-experts model), 0 for a dense
    /// model. With CPU offload the engine moves the experts of the first layers to the CPU before anything else, so a shortfall up to this
    /// size is covered by expert offload while attention and the shared layers stay on the GPU.
    /// </summary>
    /// <param name="request">Model and settings.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    public long ExpertBytes(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        lock (_lock)
        {
            var model = Get(request, cancellationToken);
            if (!model.Definition.Graphs.TryGetValue(WellKnown.DecodeGraph, out var graph))
            {
                return 0;
            }

            // A routed expert product: MatMulId over a [experts, rows, columns] weight table (as the placement planner groups them).
            return graph.Nodes
                .Where(node => node.Op.Name == "MatMulId" && node.Inputs.Length == 3 && node.Inputs[1].Weight is { Shape.Rank: 3 })
                .Select(node => node.Inputs[1].Weight!)
                .Distinct()
                .Sum(weight => weight.ByteSize);
        }
    }

    /// <summary>
    /// The share of a layer's routed experts one token reads (experts per token / experts, e.g. 8 / 128), 0 for a dense model: with experts
    /// on disk the bytes a decoded token reads from disk are about this share of the experts left there (fewer with cache hits).
    /// </summary>
    /// <param name="request">Model and settings.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    public double ExpertActiveShare(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        lock (_lock)
        {
            var model = Get(request, cancellationToken);
            if (!model.Definition.Graphs.TryGetValue(WellKnown.DecodeGraph, out var graph))
            {
                return 0;
            }

            var shares = graph.Nodes
                .Where(node => node.Op.Name == "MatMulId" && node.Inputs.Length == 3 && node.Inputs[1].Weight is { Shape.Rank: 3 } w && !w.Shape[0].IsSymbolic
                    && node.Inputs[2].Shape is { Rank: 2 } ids && !ids[1].IsSymbolic && w.Shape[0].Fixed > 0)
                .Select(node => Math.Min(1.0, (double)node.Inputs[2].Shape[1].Fixed / node.Inputs[1].Weight!.Shape[0].Fixed))
                .ToList();
            return shares.Count == 0 ? 0 : shares.Max();
        }
    }

    /// <summary>
    /// The KV cache type a load of <paramref name="request"/> builds: the explicit type of its settings, or for Auto the type of the model's
    /// KV cache states (the checkpoint's declared FP8 cache, #1023, else the engine's default); <see cref="LoadSettings.DefaultKvCacheType"/>
    /// for models without KV caches.
    /// </summary>
    /// <param name="request">Model and settings.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    public string KvCacheType(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        if (!request.Settings.IsAutoKvCache)
        {
            return request.Settings.ConcreteKvCacheType();
        }

        lock (_lock)
        {
            return BuiltKvCacheType(Get(request, cancellationToken).Definition) ?? LoadSettings.DefaultKvCacheType;
        }
    }

    /// <summary>The element type of most KV cache states of <paramref name="definition"/>'s decode graph, or null when it has none.</summary>
    /// <param name="definition">A language model's definition.</param>
    internal static string? BuiltKvCacheType(ModelDefinition definition)
    {
        if (!definition.Graphs.TryGetValue(WellKnown.DecodeGraph, out var graph))
        {
            return null;
        }

        // KV caches have a symbolic leading (sequence) dimension, the engine's multi-sequence rule; recurrent states are static.
        return graph.States.Select(value => value.State!).Where(state => state.Shape.Rank > 0 && state.Shape[0].IsSymbolic)
            .GroupBy(state => state.Type.Name, StringComparer.Ordinal)
            .OrderByDescending(group => group.Count())
            .Select(group => group.Key)
            .FirstOrDefault();
    }

    /// <summary>The weight formats of the model that load options depend on: block-scaled FP8 and NVFP4 matrices.</summary>
    /// <param name="request">Model and settings.</param>
    /// <param name="cancellationToken">Cancels reading the model.</param>
    public ModelWeightFormats WeightFormats(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        lock (_lock)
        {
            var weights = Get(request, cancellationToken).Definition.Weights.Values;
            bool fp8 = weights.Any(weight => weight.Type == DataType.F8E4M3_B128 || weight.Type == DataType.F8E4M3_B32);
            bool nvfp4 = weights.Any(weight => weight.Type == DataType.NVFP4 || weight.Type == DataType.NVFP4_GS);
            return new ModelWeightFormats(fp8, nvfp4);
        }
    }

    /// <summary>Closes the models read.</summary>
    public void Dispose()
    {
        lock (_lock)
        {
            foreach (var (_, model) in _models)
            {
                model.Dispose();
            }

            _models.Clear();
        }
    }

    /// <summary>The model read with the settings that change its graph (KV cache type, precision, batch, package graphs), most recent first.</summary>
    private LlmModel Get(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        var settings = request.Settings;
        var key = string.Join('\n', request.Path, settings.KvCacheType, settings.MatrixPrecision, settings.BatchTokens, settings.PackageGraphs);
        int index = _models.FindIndex(entry => entry.Key == key);
        if (index >= 0)
        {
            var hit = _models[index];
            _models.RemoveAt(index);
            _models.Insert(0, hit);
            return hit.Model;
        }

        var options = Options(settings);
        options.ModelPath = request.Path;
        var model = new LlmModel(TaskModel.Load(loader, options, cancellationToken));
        _models.Insert(0, (key, model));
        while (_models.Count > CachedModels)
        {
            _models[^1].Model.Dispose();
            _models.RemoveAt(_models.Count - 1);
        }

        return model;
    }

    /// <summary>The footprint of <paramref name="model"/> as the chat model loader sizes a load with <paramref name="settings"/>.</summary>
    private static ModelFootprint Footprint(LlmModel model, LoadSettings settings)
    {
        // The loader's own estimate (one slot is a one-slot multi-sequence decoder there, #714), without the image input.
        var chat = new ChatModelOptions { MaxConcurrentRequests = Math.Max(1, settings.Slots), MtpDraftTokens = settings.MtpDraftTokens, RgbImage = false };
        return LlmChatModelLoader.EstimateFootprint(model, chat, Math.Max(256, settings.ContextLength));
    }

    /// <summary>Options that read a model without a device, with the settings that change its graph.</summary>
    private static LlmLoadOptions Options(LoadSettings settings) => new()
    {
        Devices = [],
        ContextLength = Math.Max(256, settings.ContextLength),
        MaxBatchTokens = Math.Max(16, settings.BatchTokens),
        KvCacheType = settings.EngineKvCacheType,
        MatrixPrecision = settings.MatrixPrecision,
        Adapter = { PackageGraphs = settings.PackageGraphs },
    };
}
