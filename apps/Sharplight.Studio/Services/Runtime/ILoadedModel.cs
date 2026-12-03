using Sharplight.Llm.Serving;
using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// A model registered with the runtime: usually loaded on its device, possibly loading, or unloaded for idleness or memory (then it
/// reloads on its next request). Chats and API requests share it.
/// </summary>
internal interface ILoadedModel
{
    /// <summary>The id it is known by (in the chat and to API clients).</summary>
    public string Id { get; }

    /// <summary>
    /// What the model does (<see cref="Sharplight.Models.ModelKinds"/>): the kind of its model description. Every model the runtime
    /// hosts today generates text; runtime models of other kinds override it, and the model pickers follow it.
    /// </summary>
    public string Kind => Sharplight.Models.ModelKinds.TextGeneration;

    /// <summary>The file it is loaded from.</summary>
    public string Path { get; }

    /// <summary>The device it runs on.</summary>
    public ComputeDeviceOption Device { get; }

    /// <summary>The settings it is loaded with.</summary>
    public LoadSettings Settings { get; }

    /// <summary>The further files by role it was loaded with (companions, LoRA adapters, ...).</summary>
    public IReadOnlyList<(string Role, string Path)> Auxiliary => [];

    /// <summary>What it can do (vision only when the engine runs its vision tower); refined once it loaded.</summary>
    public ModelCapabilities Capabilities { get; }

    /// <summary>
    /// The tasks of a model that reads text from images on request (<see cref="ModelCapabilities.TextRecognition"/>: GLM-OCR's text / formula / table,
    /// GOT-OCR's text / format), the default first; empty when it has none or they are not known before it loaded.
    /// </summary>
    public IReadOnlyList<string> RecognitionTasks => [];

    /// <summary>
    /// The KV cache type the loaded model built (its KV cache states: an Auto setting resolves to the model's own type), or null before it
    /// loaded and for models without KV caches.
    /// </summary>
    public string? KvCacheType => null;

    /// <summary>Context length per sequence in tokens.</summary>
    public int ContextLength { get; }

    /// <summary>Life-cycle state.</summary>
    public ResidentState State { get; }

    /// <summary>Error of the last failed load.</summary>
    public string? Error { get; }

    /// <summary>Progress of a load in progress (stage and counts), else null.</summary>
    public LoadStatus? LoadStatus { get; }

    /// <summary>Requests running on it (chat and API).</summary>
    public int ActiveRequests { get; }

    /// <summary>Device memory it holds while loaded, in bytes.</summary>
    public long ResidentBytes { get; }

    /// <summary>Estimated footprint (weights, KV cache, activations) from the last load, in bytes.</summary>
    public long EstimatedBytes { get; }

    /// <summary>Kept loaded: never evicted or unloaded for idleness.</summary>
    public bool IsPinned { get; }

    /// <summary>When it was added.</summary>
    public DateTimeOffset LoadedAt { get; }

    /// <summary>When it last served a request.</summary>
    public DateTimeOffset? LastUsed { get; }

    /// <summary>Streams an answer (loading the model first when it sleeps); cancelling stops generation.</summary>
    public IAsyncEnumerable<ChatStreamUpdate> StreamChatAsync(ChatInput input, CancellationToken cancellationToken);

    /// <summary>
    /// Leases the model's task client (<see cref="Sharplight.Speech.ISpeechRecognizer"/> for speech recognition, ...), loading the model
    /// first when it sleeps. Chats use <see cref="StreamChatAsync"/>; a text-generation model serves only <see cref="Sharplight.Vision.ITextRecognizer"/>,
    /// and only when it reads text from images (<see cref="ModelCapabilities.TextRecognition"/>).
    /// </summary>
    /// <typeparam name="TClient">The client interface of the model's kind.</typeparam>
    /// <param name="cancellationToken">Cancels waiting for the load.</param>
    /// <exception cref="NotSupportedException">The model's kind has no client of this type.</exception>
    public Task<TaskClientLease<TClient>> AcquireClientAsync<TClient>(CancellationToken cancellationToken)
        where TClient : class, Sharplight.Tasks.ITaskClient
        => throw new NotSupportedException($"{Id} ({Kind}) has no {typeof(TClient).Name}.");

    /// <summary>Leases the embedder of an embedding model (kind <see cref="ModelKindCatalog.Embeddings"/>), loading the model first when it sleeps.</summary>
    /// <param name="cancellationToken">Cancels waiting for the load.</param>
    /// <exception cref="NotSupportedException">The model is not an embedding model.</exception>
    public Task<EmbedderLease> AcquireEmbedderAsync(CancellationToken cancellationToken)
        => throw new NotSupportedException($"{Id} ({Kind}) is not an embedding model.");

    /// <summary>
    /// Leases the reranker of a reranking model (kind <see cref="ModelKindCatalog.Reranker"/>, or a ColBERT model of kind
    /// <c>multi-vector-embedding</c>, which scores by MaxSim), loading the model first when it sleeps.
    /// </summary>
    /// <param name="cancellationToken">Cancels waiting for the load.</param>
    /// <exception cref="NotSupportedException">The model is not a reranking model.</exception>
    public Task<RerankerLease> AcquireRerankerAsync(CancellationToken cancellationToken)
        => throw new NotSupportedException($"{Id} ({Kind}) is not a reranking model.");

    /// <summary>
    /// The voices of the model's own voice (<see cref="ModelCapabilities.SpeechOutput"/>: MiniCPM-o 4.5's built-in voices and the saved voices of its family), loading
    /// the model first when it sleeps and its speech models on first use.
    /// </summary>
    /// <param name="cancellationToken">Cancels waiting for the load.</param>
    /// <exception cref="NotSupportedException">The model has no voice of its own.</exception>
    public Task<ChatOwnVoices> GetOwnVoicesAsync(CancellationToken cancellationToken)
        => throw new NotSupportedException($"{Id} has no voice of its own.");

    /// <summary>
    /// Takes a voice from a recording for the model's own voice and saves it in the voice library (<see cref="ChatOwnVoices.CanCreate"/>), loading the model first
    /// when it sleeps; afterwards the voice is one of <see cref="GetOwnVoicesAsync"/>.
    /// </summary>
    /// <param name="name">The voice's name (not a built-in voice's).</param>
    /// <param name="recording">The recording: the speaker alone (MiniCPM-o: at most 30 s).</param>
    /// <param name="cancellationToken">Stops between the stages.</param>
    /// <exception cref="NotSupportedException">The model has no voice of its own, or takes no voices from recordings.</exception>
    public Task CreateOwnVoiceAsync(string name, Sharplight.Audio.AudioBuffer recording, CancellationToken cancellationToken)
        => throw new NotSupportedException($"{Id} takes no voices from recordings.");

    /// <summary>Tokens <paramref name="text"/> occupies (an estimate until the model loaded once).</summary>
    public int CountTokens(string text);

    /// <summary>Prompt tokens an image occupies (with the template's markup around it), loading the model first when it sleeps.</summary>
    /// <param name="image">The image.</param>
    /// <param name="cancellationToken">Cancels waiting for the load.</param>
    /// <returns>The tokens, or null when the model takes no images or refuses this one.</returns>
    public Task<int?> CountImageTokensAsync(ImageContent image, CancellationToken cancellationToken) => Task.FromResult<int?>(null);

    /// <summary>The scheduler's counters while loaded, else null.</summary>
    public EngineMetricsSnapshot? GetMetrics();
}
