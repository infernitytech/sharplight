using System.Runtime.CompilerServices;
using Sharplight.Llm.Serving;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A resident model that streams a scripted answer.</summary>
internal sealed class FakeModel(string id, ModelCapabilities capabilities = ModelCapabilities.Chat) : ILoadedModel
{
    public string Id { get; } = id;

    public string Kind { get; init; } = Sharplight.Models.ModelKinds.TextGeneration;

    public string Path { get; init; } = $"/models/{id}.slm";

    public ComputeDeviceOption Device { get; init; } = FakeRuntime.Gpu;

    public LoadSettings Settings { get; init; } = new();

    public IReadOnlyList<(string Role, string Path)> Auxiliary { get; init; } = [];

    public ModelCapabilities Capabilities { get; } = capabilities;

    public int ContextLength => Settings.ContextLength;

    /// <summary>The KV cache type the model built (null: not reported).</summary>
    public string? KvCacheType { get; set; }

    public IReadOnlyList<string> RecognitionTasks { get; init; } = [];

    public ResidentState State { get; set; } = ResidentState.Ready;

    public string? Error => null;

    public LoadStatus? LoadStatus { get; set; }

    public int ActiveRequests { get; set; }

    public long ResidentBytes { get; set; } = 1L << 30;

    public long EstimatedBytes { get; set; } = 1L << 30;

    public bool IsPinned { get; set; } = true;

    public DateTimeOffset LoadedAt { get; } = DateTimeOffset.UtcNow;

    public DateTimeOffset? LastUsed { get; set; }

    /// <summary>The updates every request streams.</summary>
    public List<ChatStreamUpdate> Script { get; } =
    [
        ChatStreamUpdate.Reasoning("Thinking about it."),
        ChatStreamUpdate.Content("Hello"),
        ChatStreamUpdate.Content(" there!"),
        ChatStreamUpdate.Finished(new MessageStats { PromptTokens = 12, CompletionTokens = 3, PrefillMs = 10, DecodeMs = 20 }),
    ];

    /// <summary>When set, the stream waits on it after the first update (until cancelled).</summary>
    public TaskCompletionSource? Gate { get; set; }

    /// <summary>Blocking work per step (a stand-in for a graph run that holds its thread), or zero.</summary>
    public TimeSpan StepWork { get; set; }

    /// <summary>Inputs received.</summary>
    public List<ChatInput> Inputs { get; } = [];

    /// <summary>
    /// The audio of an answer spoken in the model's own voice (a request with <see cref="ChatInput.Voice"/>), attached before the text like the engine does;
    /// null: the model ignores the voice.
    /// </summary>
    public IReadOnlyList<Sharplight.Audio.AudioBuffer>? OwnAudio { get; set; }

    /// <summary>Set when the voice declines instead (its speech models failed to start).</summary>
    public Exception? OwnVoiceFailure { get; set; }

    /// <summary>Holds of the spoken answers not released yet (the engine keeps its lease until the audio was played).</summary>
    public int OwnVoiceHolds => Volatile.Read(ref _ownVoiceHolds);

    private int _ownVoiceHolds;

    public async IAsyncEnumerable<ChatStreamUpdate> StreamChatAsync(ChatInput input, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        Inputs.Add(input);
        if (input.Voice is { } voice && OwnVoiceFailure is { } failure)
        {
            voice.Decline(failure);
        }
        else if (input.Voice is { } speaking && OwnAudio is { } audio)
        {
            Interlocked.Increment(ref _ownVoiceHolds);
            speaking.Attach(Speak(audio), new Releaser(() => Interlocked.Decrement(ref _ownVoiceHolds)));
        }

        for (int i = 0; i < Script.Count; i++)
        {
            await Task.Yield();
            if (i == 1 && Gate is { } gate)
            {
                await gate.Task.WaitAsync(cancellationToken);
            }

            cancellationToken.ThrowIfCancellationRequested();
            SlowWork.Block(StepWork);
            yield return Script[i];
        }
    }

    private static async IAsyncEnumerable<Sharplight.Audio.AudioBuffer> Speak(IReadOnlyList<Sharplight.Audio.AudioBuffer> audio)
    {
        foreach (var chunk in audio)
        {
            await Task.Yield();
            yield return chunk;
        }
    }

    /// <summary>The built-in voices of the model's own voice (<see cref="ModelCapabilities.SpeechOutput"/>; the first is the default).</summary>
    public IReadOnlyList<string> OwnBuiltInVoices { get; set; } = ["default"];

    /// <summary>Where the own voice saves voices taken from recordings and finds saved ones (family <c>fake-token2wav</c>), or null: it takes none.</summary>
    public VoiceLibrary? OwnVoiceLibrary { get; set; }

    /// <summary>The recordings own voices were taken from.</summary>
    public List<(string Name, Sharplight.Audio.AudioBuffer Recording)> OwnVoicesCreated { get; } = [];

    /// <summary>How often the own voices were listed.</summary>
    public int OwnVoiceListings { get; private set; }

    public Task<ChatOwnVoices> GetOwnVoicesAsync(CancellationToken cancellationToken)
    {
        if (!Capabilities.HasFlag(ModelCapabilities.SpeechOutput))
        {
            throw new NotSupportedException($"{Id} has no voice of its own.");
        }

        OwnVoiceListings++;
        IReadOnlyList<string> saved = OwnVoiceLibrary?.List("fake-token2wav") ?? [];
        return Task.FromResult(new ChatOwnVoices(OwnBuiltInVoices[0], [.. OwnBuiltInVoices.Union(saved).Order(StringComparer.Ordinal)], OwnVoiceLibrary is null ? null : "fake-token2wav"));
    }

    public Task CreateOwnVoiceAsync(string name, Sharplight.Audio.AudioBuffer recording, CancellationToken cancellationToken)
    {
        var library = OwnVoiceLibrary ?? throw new NotSupportedException($"{Id} takes no voices from recordings.");
        OwnVoicesCreated.Add((name, recording));
        library.Save(new VoiceProfile
        {
            Name = name,
            Architecture = "fake-token2wav",
            Tensors = new Dictionary<string, VoiceTensor> { ["cache"] = VoiceTensor.From([1f]) },
        });
        return Task.CompletedTask;
    }

    /// <summary>The task clients of the model, by interface type (<see cref="ISpeechRecognizer"/>, <see cref="ISpeechSynthesizer"/>).</summary>
    public Dictionary<Type, ITaskClient> Clients { get; } = [];

    /// <summary>Leases taken so far.</summary>
    public int Leases { get; private set; }

    public Task<TaskClientLease<TClient>> AcquireClientAsync<TClient>(CancellationToken cancellationToken)
        where TClient : class, ITaskClient
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!Clients.TryGetValue(typeof(TClient), out var client))
        {
            throw new NotSupportedException($"{Id} has no {typeof(TClient).Name}.");
        }

        Leases++;
        return Task.FromResult(new TaskClientLease<TClient>((TClient)client));
    }

    /// <summary>The embedder of an embedding model (kind <c>embeddings</c>).</summary>
    public Sharplight.Embeddings.ITextEmbedder? Embedder { get; set; }

    public Task<EmbedderLease> AcquireEmbedderAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Leases++;
        return Task.FromResult(new EmbedderLease(Embedder ?? throw new NotSupportedException($"{Id} is not an embedding model.")));
    }

    /// <summary>The reranker of a reranking model (kind <c>reranker</c>).</summary>
    public Sharplight.Embeddings.ITextReranker? Reranker { get; set; }

    public Task<RerankerLease> AcquireRerankerAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Leases++;
        return Task.FromResult(new RerankerLease(Reranker ?? throw new NotSupportedException($"{Id} is not a reranking model.")));
    }

    public int CountTokens(string text) => (text.Length + 3) / 4;

    /// <summary>Tokens of an image for a model with <see cref="ModelCapabilities.Vision"/>; null refuses images.</summary>
    public int? ImageTokens { get; set; } = 100;

    public Task<int?> CountImageTokensAsync(ImageContent image, CancellationToken cancellationToken)
        => Task.FromResult(Capabilities.HasFlag(ModelCapabilities.Vision) ? ImageTokens : null);

    public EngineMetricsSnapshot? GetMetrics() => null;
}
