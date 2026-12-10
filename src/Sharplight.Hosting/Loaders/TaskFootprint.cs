using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Footprints of task models whose client factory sizes them from their graphs (<see cref="ITaskClientFactory.EstimateFootprint"/>, #2446):
/// an image generator's activations follow its native image size and the denoiser's width, which a share of the files misses (SDXL base at
/// 1024² holds 9.6 GB of compilations against 6.3 GB from its files; FLUX.1-schnell counted its T5 encoder's 3.4 GB at 25 % for activations it
/// does not have). Video generators (#2449) follow frames × width × height, upscalers their tile window and segmenters their input size the same
/// way. Speech recognizers, speech synthesizers and OCR models (#2469) count the graphs and language-model sessions their clients compile outside
/// <see cref="TaskModel.CompileComponent"/> too (Qwen3-ASR's session, Kokoro's acoustic decoder at its frame bound, GOT-OCR's session and
/// vision tower: the file rule was 1.2-6 times under them). Text embedders and rerankers (#2707) count their packed graph at its rows (the model's
/// longest input when above the batch tokens). Depth estimation, object detection and image classification stay on the file rule, which
/// is above their peaks. Other kinds, factories without an estimate and models whose definition does not load keep <see cref="FileFootprint"/>.
/// </summary>
internal static class TaskFootprint
{
    /// <summary>The task kinds sized from their graphs: loading the definition to size the model costs 0.1-0.4 s, so only where it pays.</summary>
    private static readonly HashSet<string> s_graphSized = new(StringComparer.Ordinal)
    {
        ModelKinds.ImageGeneration,
        ModelKinds.VideoGeneration,
        ModelKinds.ImageUpscaling,
        ModelKinds.ImageSegmentation,
        ModelKinds.SemanticSegmentation,
        ModelKinds.SpeechRecognition,
        ModelKinds.SpeechSynthesis,
        ModelKinds.Ocr,
        // Text embedders and rerankers compile their packed graph for the model's longest input when it exceeds the batch tokens (#2707): a
        // Qwen3-Embedding at 32,768 rows holds activations the file rule's quarter misses.
        ModelKinds.TextEmbedding,
        ModelKinds.TextReranking,
    };

    /// <summary>
    /// The footprint of <paramref name="clients"/> clients of task kind <paramref name="task"/> over the model of <paramref name="options"/>
    /// (activations and state once per client, the weights and the pool granule once), from the definition loaded without devices; null when the kind is not sized
    /// from graphs, the factory has no estimate or the definition does not load (the load itself then reports why).
    /// </summary>
    /// <param name="task">The task kind, or null (detected after the load: not sized here).</param>
    /// <param name="options">The load options (path, auxiliary files, compile settings); devices, progress and logs are not used.</param>
    /// <param name="sources">The model's sources when only their start is on disk (a download in progress), else null (a file of which only the start
    /// is there is then sized from its start too).</param>
    /// <param name="services">The services with the <see cref="ModelLoader"/> and the <see cref="TaskClientProvider"/>.</param>
    /// <param name="clients">The clients over the model.</param>
    /// <param name="cancellationToken">Cancels the definition load.</param>
    public static ModelFootprint? FromGraphs(string? task, TaskLoadOptions options, ModelSourceSet? sources, IServiceProvider services, int clients,
        CancellationToken cancellationToken)
    {
        if (task is null || !s_graphSized.Contains(task) || !TaskKindClients.ClientTypes.TryGetValue(task, out var clientType)
            || services.GetService<ModelLoader>() is not { } loader || services.GetService<TaskClientProvider>() is not { } provider)
        {
            return null;
        }

        var sizing = new TaskLoadOptions
        {
            ModelPath = options.ModelPath,
            Auxiliary = new Dictionary<string, string>(options.Auxiliary, StringComparer.Ordinal),
            Adapter = options.Adapter,
            DisabledFeatures = new HashSet<string>(options.DisabledFeatures, StringComparer.OrdinalIgnoreCase),
            MatrixPrecision = options.MatrixPrecision,
            Performance = options.Performance,
            MaxBatchTokens = options.MaxBatchTokens,
            MaxSequenceLength = options.MaxSequenceLength,
            ContextLength = options.ContextLength,
            AudioFeatureExtraction = options.AudioFeatureExtraction,
            WarmUp = false,
            WeightWarmup = false,
            FragmentationCheck = false,
        };
        if (sources is not null)
        {
            return Estimate(() => TaskModel.Load(loader, sources, sizing, cancellationToken), provider, clientType, clients, out _);
        }

        // A file of which only the start is there (a partial download sized by PlanFit) does not load: it is sized from the start of its files,
        // as chat models are (IModelImporter.OpenHeader), so that it gets the footprint of the complete file (#2800). Complete files load as
        // before, so an estimate that reads weight data keeps working.
        var footprint = Estimate(() => TaskModel.Load(loader, sizing, cancellationToken), provider, clientType, clients, out bool loaded);
        return loaded ? footprint
            : Estimate(() => TaskModel.Load(loader, loader.OpenHeader(options.ModelPath ?? "", sizing.Auxiliary), sizing, cancellationToken), provider, clientType,
                clients, out _);
    }

    /// <summary>The footprint of the model <paramref name="load"/> loads, or null when the factory has no estimate or the model does not load (<paramref name="loaded"/> false).</summary>
    private static ModelFootprint? Estimate(Func<TaskModel> load, TaskClientProvider provider, Type clientType, int clients, out bool loaded)
    {
        loaded = false;
        try
        {
            using var model = load();
            loaded = true;
            // The pool granule each client's estimate carries counts once: the pool is the device's (#2552).
            return provider.EstimateFootprint(clientType, model, clients);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            // Sized from the files instead; the load reports what is wrong with the model.
            return null;
        }
    }
}
