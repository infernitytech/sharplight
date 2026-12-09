using Microsoft.Extensions.DependencyInjection;
using Sharplight.Embeddings;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Loads <see cref="HostedModelKind.TaskModel"/> models with <see cref="TaskModelLoader"/> (the client of <see cref="HostedModelSettings.Task"/>), and
/// <see cref="HostedModelKind.Embedding"/> and <see cref="HostedModelKind.Reranker"/> models as retrieval task models (with the encoder defaults of <see cref="TaskLoadOptions.ForKind"/>):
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

        // A task model without a task kind is detected after the load among the encoder kinds (TaskKindClients.DetectTaskKind),
        // which share their load defaults.
        var hostedKind = retrievalKind ? settings.Kind : task is null ? HostedModelKind.TaskModel : TaskKindClients.HostedKind(task);
        bool detect = settings.Kind == HostedModelKind.Embedding && settings.Task is null;
        string defaultsKind = task ?? ModelKinds.TextEmbedding;
        int clients = task is null ? 1 : TaskKindClients.ClientCount(task, settings);
        return new PlacedModelLoader(hostedKind, context, () => FromGraphs(context, task, defaultsKind, clients, CancellationToken.None)?.Total
            ?? FileFootprint.Estimate(settings.Path, settings.Auxiliary.Values, clients), placement =>
        {
            var options = CreateLoadOptions(context, defaultsKind, placement);
            IReadOnlyList<IMemoryDomain> pools = [.. placement.Devices.Select(slot => new ComputeDeviceMemoryDomain(slot.Device))];
            return new TaskModelLoader(task, options, pools, context.Services, hostedKind: hostedKind, detectEmbedding: detect,
                clients: clients);
        });
    }

    /// <inheritdoc/>
    /// <remarks>Image generators from their graphs (<see cref="TaskFootprint"/>, #2446), the other kinds from their files.</remarks>
    public ModelFootprint EstimateFootprint(HostedModelLoadContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var settings = context.Settings;
        string? task = settings.Kind switch
        {
            HostedModelKind.Embedding => settings.Task ?? ModelKinds.TextEmbedding,
            HostedModelKind.Reranker => settings.Task ?? ModelKinds.TextReranking,
            _ => settings.Task,
        };
        int clients = task is null ? 1 : TaskKindClients.ClientCount(task, settings);
        return Estimate(context, task, task ?? ModelKinds.TextEmbedding, clients, cancellationToken);
    }

    private static ModelFootprint Estimate(HostedModelLoadContext context, string? task, string defaultsKind, int clients, CancellationToken cancellationToken)
        => FromGraphs(context, task, defaultsKind, clients, cancellationToken) ?? FileFootprint.EstimateFootprint(context, cancellationToken);

    private static ModelFootprint? FromGraphs(HostedModelLoadContext context, string? task, string defaultsKind, int clients, CancellationToken cancellationToken)
        => TaskFootprint.FromGraphs(task, CreateLoadOptions(context, defaultsKind, new DevicePlacement([], null)), context.Sources, context.Services, clients,
            cancellationToken);

    /// <summary>The load options of a hosted task model of kind <paramref name="defaultsKind"/> on <paramref name="placement"/>.</summary>
    internal static TaskLoadOptions CreateLoadOptions(HostedModelLoadContext context, string defaultsKind, DevicePlacement placement)
    {
        var settings = context.Settings;
        var options = TaskLoadOptions.ForKind(defaultsKind);
        options.ModelPath = settings.Path;
        options.Devices = [.. placement.Devices];
        options.Fallback = placement.Fallback;
        options.Experts = settings.Experts.Clone();
        options.DisabledFeatures.UnionWith(settings.DisabledFeatures);
        options.MatrixPrecision = settings.MatrixPrecision;
        options.Performance = settings.Performance;
        options.Adapter.PackageGraphs = settings.PackageGraphs;
        options.AudioFeatureExtraction = settings.AudioFeatureExtraction;
        options.WarmUp = settings.WarmUp;
        options.ContextLength = settings.ContextLength;
        options.Auxiliary = new Dictionary<string, string>(settings.Auxiliary, StringComparer.Ordinal);
        options.BufferPool = context.Services.GetService<BufferPool>();   // the host's pool (SharplightHostingOptions.ClearBuffersOnReturn, #1517)
        if (settings.BatchTokens > 0)
        {
            options.MaxBatchTokens = settings.BatchTokens;
        }

        if (settings.MaxSequenceLength is { } longest)
        {
            options.MaxSequenceLength = longest;
        }

        context.Options.ConfigureLoad?.Invoke(settings, options);
        options.Log ??= HostedLoadWarnings.For(context);
        return options;
    }
}
