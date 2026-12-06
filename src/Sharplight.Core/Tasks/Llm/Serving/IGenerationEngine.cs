using Sharplight.Runtime;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving;

/// <summary>
/// The engine that runs the generation requests of one loaded model: requests are submitted with their prompt layout, sampling, stops, output
/// constraint and image / audio rows (<see cref="GenerationRequest"/>), their tokens stream through the returned <see cref="GenerationHandle"/>, and
/// the handle cancels them. This is the seam between the chat layer (<see cref="Chat.ModelService"/>, the model host, the HTTP APIs, the CLI,
/// Studio, the C API, Microsoft.Extensions.AI) and the scheduler: every caller depends on it, never on one engine.
/// <para>
/// The open engine (<see cref="Hosting.SequentialEngineFactory"/>, the default) runs one request at a time per session, each with its own
/// sampling; further requests wait in a bounded FIFO queue. Continuous batching (several sequences per forward pass, a cross-request prefix
/// cache) is a Sharplight Server feature (<see cref="Hosting.BatchingEngineFactory"/>, moving to Sharplight Server, docs/migration.md).
/// </para>
/// Thread safety: all members may be called from any thread. The engine owns its decoders and <see cref="Media"/> and disposes them.
/// </summary>
public interface IGenerationEngine : IDisposable
{
    /// <summary>The tokenizer of the served model, for encoding prompts.</summary>
    public ITokenizer Tokenizer { get; }

    /// <summary>Context length of one request: prompt plus generated tokens.</summary>
    public int ContextLength { get; }

    /// <summary>Vocabulary size of the served model (length of a logits row; the domain of token masks).</summary>
    public int VocabSize { get; }

    /// <summary>Requests that run at the same time (the rest wait in the queue).</summary>
    public int MaxConcurrentRequests { get; }

    /// <summary>True when speculative decoding is active.</summary>
    public bool Speculates { get; }

    /// <summary>True once <see cref="DrainAsync"/> or <see cref="IDisposable.Dispose"/> began: new requests are rejected.</summary>
    public bool IsDraining { get; }

    /// <summary>
    /// The device loss a step of the engine reported, or null while its device works. Once set, the requests that were running or waiting have
    /// ended with it (<see cref="GenerationChunk.Failure"/>), <see cref="Submit"/> throws it, and the engine serves nothing any more: the host
    /// disposes the model, reopens the device and loads again.
    /// </summary>
    public DeviceLostException? DeviceLost { get; }

    /// <summary>Device memory the engine holds: its decoders' weights and state, speculators and <see cref="Media"/>.</summary>
    public long DeviceMemoryBytes { get; }

    /// <summary>The model's Jinja chat template, for a <see cref="Chat.ModelService"/> over this engine, or null.</summary>
    public string? ChatTemplate { get; }

    /// <summary>The sampling the model's release recommends (<see cref="LlmModel.RecommendedSampling"/>), or null.</summary>
    public SamplingDefaults? RecommendedSampling { get; }

    /// <summary>The image / audio prompt builders of an engine whose decoders take media rows (owned by the engine), or null for text only.</summary>
    public GenerationEngineMedia? Media { get; }

    /// <summary>A consistent snapshot of queue depth, running requests, token counters and latency histograms.</summary>
    public EngineMetricsSnapshot GetMetrics();

    /// <summary>Queues a request and returns immediately; read the output through the returned handle.</summary>
    /// <param name="request">The prompt tokens and generation settings.</param>
    /// <param name="cancellationToken">Cancels the request (it then finishes with <see cref="FinishReason.Cancelled"/>).</param>
    /// <exception cref="PromptTooLongException">The prompt leaves no room for at least one generated token.</exception>
    /// <exception cref="QueueFullException">The queue is full (HTTP 429).</exception>
    /// <exception cref="EngineStoppedException">The engine is draining or disposed.</exception>
    /// <exception cref="DeviceLostException">The engine's device was lost (<see cref="DeviceLost"/>).</exception>
    /// <exception cref="EngineException">The request is invalid (code <c>invalid_request</c>).</exception>
    public GenerationHandle Submit(GenerationRequest request, CancellationToken cancellationToken = default);

    /// <summary>
    /// Stops admitting requests and waits until queued and running ones finished. Returns false when <paramref name="timeout"/> elapsed first
    /// (the remaining requests are then cancelled). Dispose the engine afterwards.
    /// </summary>
    /// <param name="timeout">How long to wait for running requests.</param>
    /// <param name="cancellationToken">Stops waiting; admission stays closed.</param>
    /// <returns>True when every request finished in time.</returns>
    public Task<bool> DrainAsync(TimeSpan timeout, CancellationToken cancellationToken = default);
}
