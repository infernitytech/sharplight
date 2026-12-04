namespace Sharplight.Tasks;

/// <summary>
/// The common shape of every task client (text generation, speech recognition, speech synthesis, image generation, and kinds added
/// later): created for a loaded <see cref="TaskModel"/> by an <see cref="ITaskClientFactory"/>, it owns its compiled graphs and
/// device state (not the model) and releases them on <see cref="IDisposable.Dispose"/>. Requests are asynchronous, take an options
/// object and a <see cref="CancellationToken"/>, and come in a whole-result and a streaming form.
/// <para>
/// Mirrors the client pattern of Microsoft.Extensions.AI (<c>IChatClient</c>, <c>ISpeechToTextClient</c>, <c>IImageGenerator</c>):
/// metadata, <see cref="GetService"/> for the underlying objects, options per request. Sharplight.Extensions.AI adapts the clients
/// to those interfaces.
/// </para>
/// <para>
/// Threading contract: every <c>...Async</c> method returns to its caller before compiling or running a graph; the compute runs on a
/// background thread, so calling a client from a UI thread never blocks it. Streaming methods produce on a background loop that does
/// not wait for the consumer, observe the <see cref="CancellationToken"/> between steps (a denoising step, a decoded window, a token),
/// and finish the step in progress before the enumeration ends, so the client is idle once it has. Continuations never capture the
/// caller's synchronization context. The built-in clients run one request at a time (later ones wait); disposing a client while a
/// request runs is not supported.
/// </para>
/// </summary>
public interface ITaskClient : IDisposable
{
    /// <summary>What the client runs: its model kind, model name and architecture.</summary>
    public TaskClientMetadata Metadata { get; }

    /// <summary>
    /// Returns an object of <paramref name="serviceType"/> that the client holds (e.g. the <see cref="TaskModel"/>, or the
    /// <c>LlmModel</c> of a text generator), or <see langword="null"/>.
    /// </summary>
    /// <param name="serviceType">The requested type.</param>
    /// <param name="serviceKey">An optional key; implementations without keyed services return <see langword="null"/> for any key.</param>
    public object? GetService(Type serviceType, object? serviceKey = null);

    /// <summary>
    /// Does ahead the work the first request would otherwise do that does not depend on the request: compiling the client's graphs
    /// (kernels, pipelines, buffers) and a short warm-up run through them, so the first real request runs at warm speed. Hosts call it
    /// right after creating a client when <see cref="TaskLoadOptions.WarmUp"/> is set (<see cref="TaskClientProvider.CreateAsync{TClient}"/>,
    /// the hosted task-model loader). The default does nothing; clients that compile lazily override it. Call it through the interface
    /// type (a default interface method). Wrappers of a client forward it.
    /// </summary>
    /// <param name="cancellationToken">Stops the preparation; the client stays usable and compiles on its first request instead.</param>
    public Task PrepareAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
}
