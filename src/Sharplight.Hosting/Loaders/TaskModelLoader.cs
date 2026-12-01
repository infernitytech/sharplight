using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Loads a task-layer model (speech recognition, speech synthesis, image generation, text embedding, ...) onto devices shared with the other models of
/// the host. The footprint is estimated from the files before anything is read (the weights plus room for activations and state), so the
/// host can evict other models first; <see cref="IPreparedModel.Load(long?, CancellationToken)"/> reads the model and creates the client of its kind
/// (<see cref="TaskKindClients"/>).
/// </summary>
/// <param name="taskKind">The task kind (<see cref="ModelKinds"/>), which selects the client.</param>
/// <param name="options">The load options (<see cref="TaskLoadOptions.ModelPath"/>, devices, compile settings, progress).</param>
/// <param name="devices">The devices of the options, as memory pools of the host.</param>
/// <param name="services">The services that provide the <see cref="ModelLoader"/> and the <see cref="TaskClientProvider"/>.</param>
/// <param name="cancellation">Cancelled to abandon a load (with the token of <see cref="Prepare"/> and of <see cref="IPreparedModel.Load(long?, CancellationToken)"/>);
/// it cancels compilations of the loaded model only while the load runs: set <see cref="TaskLoadOptions.CancellationToken"/> to abandon the model's later
/// compilations too.</param>
/// <param name="hostedKind">The host kind, or null for <see cref="TaskKindClients.HostedKind"/> of <paramref name="taskKind"/> (a ColBERT model hosted
/// as a <see cref="ModelKind.Reranker"/> has task kind <see cref="ModelKinds.MultiVectorEmbedding"/>).</param>
/// <param name="detectEmbedding">With task kind <see cref="ModelKinds.TextEmbedding"/>: create the client of the kind the loaded model is
/// (<see cref="TaskKindClients.DetectEmbeddingTask"/>: multi-vector, sparse or dense).</param>
public sealed class TaskModelLoader(string taskKind, TaskLoadOptions options, IReadOnlyList<IMemoryDomain> devices, IServiceProvider services,
    CancellationToken cancellation = default, ModelKind? hostedKind = null, bool detectEmbedding = false) : IHostedModelLoader
{
    /// <inheritdoc/>
    public ModelKind Kind => hostedKind ?? TaskKindClients.HostedKind(taskKind);

    /// <inheritdoc/>
    public IPreparedModel Prepare(CancellationToken cancellationToken = default)
    {
        long bytes = FileFootprint.Estimate(options.ModelPath ?? "", options.Auxiliary.Values);
        cancellationToken.ThrowIfCancellationRequested();
        return new FileSizedPreparedModel(FileSizedPreparedModel.Spread(bytes, devices), ct => Load(bytes, cancellationToken, ct));
    }

    private TaskModelInstance Load(long bytes, CancellationToken prepare, CancellationToken load)
    {
        // The three tokens cancel the read and the compilations of the clients created here; the source is released once loaded, so later
        // compilations of the model observe only TaskLoadOptions.CancellationToken.
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellation, prepare, load);
        var model = TaskModel.Load(services.GetRequiredService<ModelLoader>(), options, linked.Token);
        try
        {
            var provider = services.GetService<TaskClientProvider>()
                ?? throw new InvalidOperationException("The services have no task client provider (services.AddSharplight()).");
            var kind = detectEmbedding && taskKind == ModelKinds.TextEmbedding ? TaskKindClients.DetectEmbeddingTask(provider, model) : taskKind;
            var client = TaskKindClients.Create(provider, model, kind);
            return new TaskModelInstance(model, [client], bytes, Kind);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }
}
