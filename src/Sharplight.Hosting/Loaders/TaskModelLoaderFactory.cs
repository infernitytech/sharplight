using Sharplight.Embeddings;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Loads <see cref="ModelKind.Task"/> models with <see cref="TaskModelLoader"/> (the client of <see cref="HostedModelSettings.Task"/>), and
/// <see cref="ModelKind.Embedding"/> and <see cref="ModelKind.Reranker"/> models as retrieval task models (with the encoder defaults of <see cref="TaskLoadOptions.ForKind"/>):
/// an embedding model without a <see cref="HostedModelSettings.Task"/> gets the client of what it is (ColBERT → <see cref="IMultiVectorEmbedder"/>,
/// SPLADE → <see cref="ISparseEmbedder"/>, else <see cref="ITextEmbedder"/>), a reranker the <see cref="ITextReranker"/> (cross-encoders, and
/// ColBERT models by MaxSim); <see cref="HostedModelSettings.Task"/> can name the kind instead (<see cref="TaskKindClients.RetrievalTasks"/>).
/// Task models of an embedding kind (<c>multi-vector-embedding</c>, <c>sparse-embedding</c>) are hosted as <see cref="ModelKind.Embedding"/>;
/// those of the classification kinds (<c>text-classification</c>, <c>zero-shot-classification</c>, <c>token-classification</c>) stay
/// <see cref="ModelKind.Task"/> models and load with the same encoder defaults. A task model without a <see cref="HostedModelSettings.Task"/>
/// gets the kind its graphs prove (<see cref="TaskKindClients.DetectTaskKind"/>: GLiNER → <c>entity-extraction</c>, a token classifier →
/// <c>token-classification</c>), with the encoder defaults; any other model fails its load and has to name its kind.
/// </summary>
public sealed class TaskModelLoaderFactory : IHostedModelLoaderFactory
{
    /// <inheritdoc/>
    public bool CanLoad(HostedModelSettings model) => model?.Kind is ModelKind.Task or ModelKind.Embedding or ModelKind.Reranker;

    /// <inheritdoc/>
    public IHostedModelLoader CreateLoader(HostedModelLoadContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var settings = context.Settings;
        bool retrievalKind = settings.Kind is ModelKind.Embedding or ModelKind.Reranker;
        var task = settings.Kind switch
        {
            ModelKind.Embedding => settings.Task ?? ModelKinds.TextEmbedding,
            ModelKind.Reranker => settings.Task ?? ModelKinds.TextReranking,
            _ => settings.Task,
        };
        if (retrievalKind && !TaskKindClients.RetrievalTasks(settings.Kind).Contains(task!))
        {
            throw new ArgumentException($"{settings.Kind} model '{settings.Name}' names task kind '{task}'; expected one of "
                + $"{string.Join(", ", TaskKindClients.RetrievalTasks(settings.Kind))}.", nameof(context));
        }

        // A task model without a task kind is detected after the load among the encoder kinds (TaskKindClients.DetectTaskKind),
        // which share their load defaults.
        var hostedKind = retrievalKind ? settings.Kind : task is null ? ModelKind.Task : TaskKindClients.HostedKind(task);
        bool detect = settings.Kind == ModelKind.Embedding && settings.Task is null;
        string defaultsKind = task ?? ModelKinds.TextEmbedding;
        int clients = task is null ? 1 : TaskKindClients.ClientCount(task, settings);
        return new PlacedModelLoader(hostedKind, context, () => FileFootprint.Estimate(settings.Path, settings.Auxiliary.Values, clients), placement =>
        {
            var options = TaskLoadOptions.ForKind(defaultsKind);
            options.ModelPath = settings.Path;
            options.Devices = [.. placement.Devices];
            options.Fallback = placement.Fallback;
            options.ExpertsOnDisk = settings.ExpertsOnDisk;
            options.ExpertCacheBytes = settings.ExpertCacheBytes;
            options.ExpertReadDepth = settings.ExpertReadDepth;
            options.ExpertPredictionLayers = settings.ExpertPredictionLayers;
            options.MatrixPrecision = settings.MatrixPrecision;
            options.Adapter.PackageGraphs = settings.PackageGraphs;
            options.ContextLength = settings.ContextLength;
            if (settings.BatchTokens > 0)
            {
                options.MaxBatchTokens = settings.BatchTokens;
            }

            options.AllowReducedPrecision = settings.ReducedPrecision;
            options.BlockScaledFp8 = settings.BlockScaledFp8;
            options.Auxiliary = new Dictionary<string, string>(settings.Auxiliary, StringComparer.Ordinal);
            context.Options.ConfigureLoad?.Invoke(settings, options);
            options.Log ??= HostedLoadWarnings.For(context);
            IReadOnlyList<IMemoryDomain> pools = [.. placement.Devices.Select(slot => new ComputeDeviceMemoryDomain(slot.Device))];
            return new TaskModelLoader(task, options, pools, context.Services, hostedKind: hostedKind, detectEmbedding: detect,
                clients: clients);
        });
    }
}
