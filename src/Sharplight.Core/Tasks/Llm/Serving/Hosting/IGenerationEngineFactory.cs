using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// Creates the <see cref="IGenerationEngine"/> of a loaded chat model and sizes it for the model host. Registered through DI (the hosting
/// packages register <see cref="SequentialEngineFactory"/>; a host replaces the registration to serve another engine) or set per model on
/// <see cref="ChatModelOptions.Engine"/>.
/// </summary>
public interface IGenerationEngineFactory
{
    /// <summary>Short name of the engine (<c>sequential</c>, <c>batching</c>) for logs and status pages.</summary>
    public string Name { get; }

    /// <summary>
    /// The device memory an engine of <paramref name="model"/> with <paramref name="options"/> takes: weights, KV / recurrent state and
    /// activations of its decoders, draft heads and media towers (not the model's own voice).
    /// </summary>
    /// <param name="model">The model (a header-only load is enough).</param>
    /// <param name="options">The serving options.</param>
    /// <param name="contextLength">Context length per request.</param>
    /// <param name="devices">The placement's devices in pipeline order (empty when not placed yet).</param>
    public ModelFootprint EstimateFootprint(LlmModel model, ChatModelOptions options, int contextLength, IReadOnlyList<DeviceInfo> devices);

    /// <summary>
    /// The fewest bytes an engine of <paramref name="model"/> can be loaded into on one device by shrinking what the engine may shrink (a
    /// default-sized shared KV pool), or null when it cannot shrink below <see cref="EstimateFootprint"/>.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="options">The serving options.</param>
    /// <param name="contextLength">Context length per request.</param>
    /// <param name="devices">The placement's devices in pipeline order.</param>
    public long? EstimateSmallestBytes(LlmModel model, ChatModelOptions options, int contextLength, IReadOnlyList<DeviceInfo> devices);

    /// <summary>Compiles and starts the engine. The engine does not own the model: dispose the engine first.</summary>
    /// <param name="context">The model, options and memory limit.</param>
    /// <param name="cancellationToken">Cancels between the compilations.</param>
    public IGenerationEngine Create(GenerationEngineContext context, CancellationToken cancellationToken = default);

    /// <summary>
    /// Compiles what <see cref="Create"/> compiles (decoders, draft heads, media towers) without starting an engine and releases it again: with
    /// load options that record into an artifact store, a later load finds every kernel there.
    /// </summary>
    /// <param name="context">The model and options.</param>
    /// <param name="cancellationToken">Cancels between the compilations.</param>
    public void Compile(GenerationEngineContext context, CancellationToken cancellationToken = default);
}
