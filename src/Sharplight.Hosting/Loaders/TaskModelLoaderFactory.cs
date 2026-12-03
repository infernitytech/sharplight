using Sharplight.Llm.Embeddings;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Loads <see cref="HostedModelKind.TaskModel"/> models with <see cref="TaskModelLoader"/> (the client of <see cref="HostedModelSettings.Task"/>), and
/// <see cref="HostedModelKind.Embedding"/> and <see cref="HostedModelKind.Reranker"/> models as retrieval task models (with <see cref="TextEmbeddingLoadDefaults"/>):
/// an embedding model without a <see cref="HostedModelSettings.Task"/> gets the client of what it is (ColBERT → <see cref="IMultiVectorEmbedder"/>,
/// SPLADE → <see cref="ISparseEmbedder"/>, else <see cref="ITextEmbedder"/>), a reranker the <see cref="ITextReranker"/> (cross-encoders, and
/// ColBERT models by MaxSim); <see cref="HostedModelSettings.Task"/> can name the kind instead (<see cref="TaskKindClients.RetrievalTasks"/>).
/// Task models of an embedding kind (<c>multi-vector-embedding</c>, <c>sparse-embedding</c>) are hosted as <see cref="HostedModelKind.Embedding"/>;
/// those of the classification kinds (<c>text-classification</c>, <c>zero-shot-classification</c>, <c>token-classification</c>) stay
/// <see cref="HostedModelKind.TaskModel"/> models and load with the same encoder defaults. A task model without a <see cref="HostedModelSettings.Task"/>
/// gets the kind its graphs prove (<see cref="TaskKindClients.DetectTaskKind"/>: GLiNER → <c>entity-extraction</c>, a token classifier →
/// <c>token-classification</c>), with the encoder defaults; any other model fails its load and has to name its kind.
/// </summary>
internal sealed class TaskModelLoaderFactory : IHostedModelLoaderFactory
{
    /// <inheritdoc/>
    public bool CanLoad(HostedModelSettings model) => model?.Kind is HostedModelKind.TaskModel or HostedModelKind.Embedding or HostedModelKind.Reranker;

    /// <inheritdoc/>
    public IHostedModelLoader CreateLoader(HostedModelLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var settings = context.Settings;
        bool retrievalKind = settings.Kind is HostedModelKind.Embedding or HostedModelKind.Reranker;
        var task = settings.Kind switch
        {
            HostedModelKind.Embedding => settings.Task ?? ModelKinds.TextEmbedding,
            HostedModelKind.Reranker => settings.Task ?? ModelKinds.TextReranking,
            _ => settings.Task,
        };
        if (retrievalKind && !TaskKindClients.RetrievalTasks(settings.Kind).Contains(task!))
        {
            throw new ArgumentException($"{settings.Kind} model '{settings.Name}' names task kind '{task}'; expected one of "
                + $"{string.Join(", ", TaskKindClients.RetrievalTasks(settings.Kind))}.", nameof(context));
        }

        // A task model without a task kind is detected after the load among the encoder kinds (TaskKindClients.DetectTaskKind).
        var hostedKind = retrievalKind ? settings.Kind : task is null ? HostedModelKind.TaskModel : TaskKindClients.HostedKind(task);
        bool detect = settings.Kind == HostedModelKind.Embedding && settings.Task is null;
        bool retrieval = retrievalKind || task is null || TaskKindClients.UsesEncoderDefaults(task);
        int clients = task is null ? 1 : TaskKindClients.ClientCount(task, settings);
        return new PlacedModelLoader(hostedKind, context, () => FileFootprint.Estimate(settings.Path, settings.Auxiliary.Values, clients), placement =>
        {
            var options = new TaskLoadOptions
            {
                ModelPath = settings.Path,
                Devices = [.. placement.Devices],
                Fallback = placement.Fallback,
                ExpertsOnDisk = settings.ExpertsOnDisk,
                ExpertCacheBytes = settings.ExpertCacheBytes,
                ExpertReadDepth = settings.ExpertReadDepth,
                ExpertPredictionLayers = settings.ExpertPredictionLayers,
                MatrixPrecision = settings.MatrixPrecision,
                Adapter = { PackageGraphs = settings.PackageGraphs },
                ContextLength = settings.ContextLength,
                MaxBatchTokens = settings.BatchTokens > 0 ? settings.BatchTokens : retrieval ? TextEmbeddingLoadDefaults.MaxBatchTokens : new TaskLoadOptions().MaxBatchTokens,
                HalfPrecisionMatrices = retrieval ? null : false,
                AllowReducedPrecision = settings.ReducedPrecision,
                BlockScaledFp8 = settings.BlockScaledFp8,
                Auxiliary = new Dictionary<string, string>(settings.Auxiliary, StringComparer.Ordinal),
            };
            context.Options.ConfigureLoad?.Invoke(settings, options);
            options.Log ??= HostedLoadWarnings.For(context);
            IReadOnlyList<IMemoryDomain> pools = [.. placement.Devices.Select(slot => new ComputeDeviceMemoryDomain(slot.Device))];
            return new TaskModelLoader(task, options, pools, context.Services, hostedKind: hostedKind, detectEmbedding: detect,
                clients: clients);
        });
    }
}
