using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Loaders;

/// <summary>
/// Loads a task-layer model (speech recognition, speech synthesis, image generation, text embedding, ...) onto devices shared with the other models of
/// the host. The footprint is estimated before the weights are read — from the graphs the client prepares for kinds whose factory sizes them (image
/// generation, <see cref="TaskFootprint"/>), else from the files (the weights plus room for activations and state) —, so the host can evict other
/// models first; after the load the model reports what it holds (<see cref="Resident"/>); <see cref="IPreparedModel.Load(long?, CancellationToken)"/> reads the model and creates the client of its kind
/// (<see cref="TaskKindClients"/>).
/// </summary>
/// <param name="taskKind">The task kind (<see cref="ModelKinds"/>), which selects the client; null for the kind the loaded model's graphs prove
/// (<see cref="TaskKindClients.DetectTaskKind"/>: entity extraction or token classification; the load fails for other models).</param>
/// <param name="options">The load options (<see cref="TaskLoadOptions.ModelPath"/>, devices, compile settings, progress).</param>
/// <param name="devices">The devices of the options, as memory pools of the host.</param>
/// <param name="services">The services that provide the <see cref="ModelLoader"/> and the <see cref="TaskClientProvider"/>.</param>
/// <param name="cancellation">Cancelled to abandon a load (with the token of <see cref="Prepare"/> and of <see cref="IPreparedModel.Load(long?, CancellationToken)"/>);
/// it cancels compilations of the loaded model only while the load runs (the linked token is released afterwards); the host abandons a loaded model by
/// unloading it.</param>
/// <param name="hostedKind">The host kind, or null for <see cref="TaskKindClients.HostedKind"/> of <paramref name="taskKind"/> (a ColBERT model hosted
/// as a <see cref="HostedModelKind.Reranker"/> has task kind <see cref="ModelKinds.MultiVectorEmbedding"/>).</param>
/// <param name="detectEmbedding">With task kind <see cref="ModelKinds.TextEmbedding"/>: create the client of the kind the loaded model is
/// (<see cref="TaskKindClients.DetectEmbeddingTask"/>: multi-vector, sparse or dense).</param>
/// <param name="clients">The clients to create over the loaded model (they share its weights; each runs one request at a time): more than one for the
/// concurrent conversations of a speech-to-speech model or the live transcriptions of a speech recognizer (<see cref="TaskKindClients.ClientCount(string, HostedModelSettings)"/>;
/// the footprint counts activations and state once per client).</param>
public sealed class TaskModelLoader(string? taskKind, TaskLoadOptions options, IReadOnlyList<IMemoryDomain> devices, IServiceProvider services,
    CancellationToken cancellation = default, HostedModelKind? hostedKind = null, bool detectEmbedding = false, int clients = 1) : IHostedModelLoader
{
    /// <inheritdoc/>
    public HostedModelKind Kind => hostedKind ?? (taskKind is null ? HostedModelKind.TaskModel : TaskKindClients.HostedKind(taskKind));

    /// <inheritdoc/>
    public IPreparedModel Prepare(CancellationToken cancellationToken = default)
    {
        long bytes = TaskFootprint.FromGraphs(taskKind, options, null, services, clients, cancellationToken)?.Total
            ?? FileFootprint.Estimate(options.ModelPath ?? "", options.Auxiliary.Values, clients);
        cancellationToken.ThrowIfCancellationRequested();
        return new FileSizedPreparedModel(FileSizedPreparedModel.Spread(bytes, devices), ct => Load(bytes, cancellationToken, ct),
            options.DeviceReserveBytes ?? PlacementOptions.DefaultReserveFor(options.Devices));
    }

    private TaskModelInstance Load(long bytes, CancellationToken prepare, CancellationToken load)
    {
        // The three tokens cancel the read and the compilations of the clients created here; the source is released once loaded, so later
        // compilations of the model are not tied to them (the model's lifetime token is never cancelled afterwards; unloading disposes it).
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellation, prepare, load);
        long allocatedBefore = Allocated();
        var model = TaskModel.Load(services.GetRequiredService<ModelLoader>(), options, linked.Token);
        var created = new List<ITaskClient>();
        try
        {
            var provider = services.GetService<TaskClientProvider>()
                ?? throw new InvalidOperationException("The services have no task client provider (services.AddSharplight()).");
            var kind = detectEmbedding && taskKind == ModelKinds.TextEmbedding ? TaskKindClients.DetectEmbeddingTask(provider, model)
                : taskKind ?? TaskKindClients.DetectTaskKind(model)
                ?? throw new NotSupportedException($"The task model '{options.ModelPath}' names no task kind ('task') and its graphs do not show one: "
                    + "set the task kind (speech-recognition, image-generation, ...).");
            for (int i = 0; i < Math.Max(1, clients); i++)
            {
                created.Add(TaskKindClients.Create(provider, model, kind));
            }

            // Compile the clients' graphs and warm them up now (TaskLoadOptions.WarmUp, #1463), not in their first requests. One after the other:
            // the later clients find the first one's kernels and pipelines compiled.
            foreach (var client in created)
            {
                TaskClientProvider.PrepareAsync(client, model, linked.Token).GetAwaiter().GetResult();
            }

            return new TaskModelInstance(model, created, Resident(model.DeviceMemoryBytes, Allocated() - allocatedBefore, bytes), Kind);
        }
        catch
        {
            foreach (var client in created)
            {
                client.Dispose();
            }

            model.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The device bytes a loaded task model reports as resident (#2446), as a chat model reports its engine's: what its compilations hold
    /// (<paramref name="compiled"/>, <see cref="TaskModel.DeviceMemoryBytes"/>) or what its devices' pools allocated during the load
    /// (<paramref name="allocated"/>, <see cref="DeviceMemoryInfo.UsedByUs"/>: also graphs a client compiles outside the model's tally and
    /// driver objects of the segments), whichever is larger. The host serializes loads, so the growth is this model's. Neither known (a model
    /// whose clients compile nothing at load, no warm-up): the <paramref name="estimate"/>, which is then all the host can account.
    /// </summary>
    internal static long Resident(long compiled, long allocated, long estimate)
    {
        long measured = Math.Max(compiled, allocated);
        return measured > 0 ? measured : estimate;
    }

    /// <summary>Bytes the model's devices have allocated in this process (<see cref="DeviceMemoryInfo.UsedByUs"/>), each pool counted once.</summary>
    private long Allocated()
    {
        long bytes = 0;
        foreach (var domain in devices.DistinctBy(domain => domain.Id))
        {
            try
            {
                bytes += domain.GetMemoryInfo().UsedByUs;
            }
            catch (Exception e) when (e is not OperationCanceledException and not OutOfMemoryException)
            {
                // A pool that cannot report its figures adds nothing; the compilations' tally still counts.
            }
        }

        return bytes;
    }
}
