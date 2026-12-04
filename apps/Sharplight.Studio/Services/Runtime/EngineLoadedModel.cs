using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Threading;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// A model registered by <see cref="EngineModelRuntime"/> on its <see cref="ModelHost"/>. Each request takes a lease (loading the
/// model when it sleeps). Every conversation runs through the model's batching engine: images too, for a model loaded with its vision
/// encoder (they are batched with text requests and share the prefix cache). A decoder-only OCR model (<see cref="ModelCapabilities.TextRecognition"/>)
/// also hands out an <see cref="ITextRecognizer"/> (<see cref="AcquireClientAsync{TClient}"/>) whose requests go through that engine too. A model with a
/// voice of its own (<see cref="ModelServiceOptions.SpeechOutput"/>: MiniCPM-o's TTS and token2wav companions) has <see cref="ModelCapabilities.SpeechOutput"/>
/// and speaks the answer of a request that carries a <see cref="ChatInput.Voice"/> (<see cref="ChatRequest.Speech"/>, #1180).
/// </summary>
internal sealed class EngineLoadedModel : IEngineModel
{
    private const int CharactersPerToken = 4;

    private readonly ModelHost _host;
    private readonly Action _changed;
    private readonly UpdateThrottle _publish;
    private bool _reasoningTemplate;
    private Func<string, int>? _countTokens;
    private LoadProgressTracker _tracker = new();
    private bool _hasProgress;

    public EngineLoadedModel(ModelLoadRequest request, ComputeDeviceOption device, ModelHost host, bool pinned, ModelCapabilities capabilities, Action changed)
    {
        Id = request.Id;
        Path = request.Path;
        Device = device;
        Settings = request.Settings;
        IsPinned = pinned;
        Capabilities = capabilities | ModelCapabilities.Chat;
        RecognitionTasks = capabilities.HasFlag(ModelCapabilities.TextRecognition) ? request.RecognitionTasks ?? [] : [];
        ContextLength = request.Settings.ContextLength;
        _host = host;
        _changed = changed;
        _publish = new UpdateThrottle(PublishNow);
        LoadedAt = DateTimeOffset.UtcNow;
    }

    /// <inheritdoc/>
    public string Id { get; }

    /// <inheritdoc/>
    public string Path { get; }

    /// <inheritdoc/>
    public ComputeDeviceOption Device { get; }

    /// <inheritdoc/>
    public LoadSettings Settings { get; }

    /// <inheritdoc/>
    public ModelCapabilities Capabilities { get; private set; }

    /// <inheritdoc/>
    public string? KvCacheType { get; private set; }

    /// <inheritdoc/>
    public int ContextLength { get; private set; }

    /// <inheritdoc/>
    public bool IsPinned { get; }

    /// <inheritdoc/>
    public DateTimeOffset LoadedAt { get; }

    /// <inheritdoc/>
    public LoadStatus? LoadStatus { get; private set; }

    /// <summary>Receives load progress while <see cref="EngineModelRuntime.LoadAsync"/> waits for this model.</summary>
    public IProgress<LoadStatus>? LoadListener { get; set; }

    /// <summary>Cancelled to abandon a load in progress (the model is being removed).</summary>
    public CancellationTokenSource Abandon { get; } = new();

    /// <inheritdoc/>
    public ResidentState State => ToState(_host.Get(Id));

    /// <inheritdoc/>
    public string? Error => _host.Get(Id)?.Error;

    /// <inheritdoc/>
    public int ActiveRequests => _host.Get(Id)?.ActiveLeases ?? 0;

    /// <inheritdoc/>
    public long ResidentBytes => _host.Get(Id)?.ResidentBytes ?? 0;

    /// <inheritdoc/>
    public long EstimatedBytes => _host.Get(Id)?.EstimatedBytes ?? 0;

    /// <inheritdoc/>
    public DateTimeOffset? LastUsed => _host.Get(Id)?.LastUsed;

    /// <summary>Maps the host's view of a model to the app's states.</summary>
    internal static ResidentState ToState(ModelInfo? info) => info?.State switch
    {
        ModelState.Loading => ResidentState.Loading,
        ModelState.Loaded => info.ActiveLeases > 0 ? ResidentState.Busy : ResidentState.Ready,
        ModelState.Unloading => ResidentState.Unloading,
        ModelState.Failed => ResidentState.Failed,
        _ => ResidentState.Sleeping,
    };

    /// <inheritdoc/>
    public IAsyncEnumerable<ChatStreamUpdate> StreamChatAsync(ChatInput input, CancellationToken cancellationToken)
    {
        if (input.HasImages && _countTokens is not null && !Capabilities.HasFlag(ModelCapabilities.Vision))
        {
            throw new NotSupportedException($"{Id} has no vision tower the engine can run, so it cannot read images.");
        }

        if (input.HasAudio && _countTokens is not null && !Capabilities.HasFlag(ModelCapabilities.AudioInput))
        {
            throw new NotSupportedException($"{Id} has no audio tower the engine can run, so it cannot listen to recordings.");
        }

        if (input.HasVideo && _countTokens is not null && !Capabilities.HasFlag(ModelCapabilities.VideoInput))
        {
            throw new NotSupportedException($"{Id} cannot take video (it needs a video-capable vision tower and a video decoder), so it cannot watch videos.");
        }

        return StreamAsync(input, cancellationToken);
    }

    /// <summary>
    /// The recognition tasks of a decoder-only OCR model, the default first; else empty. Before the first load they are the library's
    /// (<see cref="ModelLoadRequest.RecognitionTasks"/>), the loaded model's metadata replaces them.
    /// </summary>
    public IReadOnlyList<string> RecognitionTasks { get; private set; } = [];

    /// <summary>
    /// Leases an <see cref="ITextRecognizer"/> over the chat instance of a decoder-only OCR model (GLM-OCR, GOT-OCR 2.0), loading it first when it sleeps:
    /// each recognition is a greedy chat request with the image and the task's prompt on the model's batching engine (<see cref="EngineChatTextRecognizer"/>),
    /// so it needs no session or vision encoder beside the engine's.
    /// </summary>
    /// <remarks>
    /// A chat model that hears recordings and speaks in its own voice (<see cref="ModelCapabilities.SpeechConversation"/>: Qwen2.5-Omni, #1193) hands out its
    /// turn-based <see cref="ISpeechConversation"/> (<see cref="ChatSpeechConversation"/>) over the same engine: one per loaded instance, so conversations take turns.
    /// </remarks>
    /// <exception cref="NotSupportedException">Any other client type, or a model without recognition tasks or vision tower, or without audio input and a voice of its own.</exception>
    public async Task<TaskClientLease<TClient>> AcquireClientAsync<TClient>(CancellationToken cancellationToken)
        where TClient : class, ITaskClient
    {
        if (typeof(TClient) == typeof(ISpeechConversation))
        {
            return await AcquireConversationAsync<TClient>(cancellationToken).ConfigureAwait(false);
        }

        if (typeof(TClient) != typeof(ITextRecognizer) || _countTokens is not null && !Capabilities.HasFlag(ModelCapabilities.TextRecognition))
        {
            throw new NotSupportedException($"{Id} (a chat model) has no {typeof(TClient).Name}.");
        }

        var lease = await _host.AcquireAsync(Id, HostedModelKind.Chat, cancellationToken).ConfigureAwait(false);
        try
        {
            var instance = lease.As<IChatModel>();
            var definition = instance.Model?.Definition;
            var tasks = definition is null ? [] : Runtime.RecognitionTasks.Read(definition.SourceMetadata);
            if (definition is null || tasks.Count == 0 || !instance.Service.SupportsImages)
            {
                throw new NotSupportedException($"{Id} does not read text from images: it lists no recognition tasks or has no vision tower the engine can run.");
            }

            ITextRecognizer recognizer = new EngineChatTextRecognizer(instance.Service, tasks, TaskClientMetadata.For(definition));
            return new TaskClientLease<TClient>((TClient)recognizer, lease);
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    private async Task<TaskClientLease<TClient>> AcquireConversationAsync<TClient>(CancellationToken cancellationToken)
        where TClient : class, ITaskClient
    {
        if (_countTokens is not null && !Capabilities.HasFlag(ModelCapabilities.SpeechConversation))
        {
            throw new NotSupportedException($"{Id} cannot hold a spoken conversation: it needs audio input and a voice of its own.");
        }

        var lease = await _host.AcquireAsync(Id, HostedModelKind.Chat, cancellationToken).ConfigureAwait(false);
        try
        {
            var instance = lease.As<IChatModel>();
            var metadata = instance.Model?.Definition is { } definition ? TaskClientMetadata.For(definition) : null;
            ISpeechConversation conversation = ChatSpeechConversation.For(instance.Service, metadata);
            return new TaskClientLease<TClient>((TClient)conversation, lease);
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public async Task<ChatOwnVoices> GetOwnVoicesAsync(CancellationToken cancellationToken)
    {
        using var lease = await _host.AcquireAsync(Id, HostedModelKind.Chat, cancellationToken).ConfigureAwait(false);
        var own = OwnVoiceOf(lease);
        var voices = await own.GetVoicesAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
        return new ChatOwnVoices(own.DefaultVoice, voices, own.VoiceArchitecture);
    }

    /// <inheritdoc/>
    /// <remarks>The chat model's voice saves the voice to the voice library it was loaded with (<see cref="ChatModelOptions.VoiceLibrary"/>: Studio's).</remarks>
    public async Task CreateOwnVoiceAsync(string name, AudioBuffer recording, CancellationToken cancellationToken)
    {
        using var lease = await _host.AcquireAsync(Id, HostedModelKind.Chat, cancellationToken).ConfigureAwait(false);
        var own = OwnVoiceOf(lease);
        if (own.VoiceArchitecture is null)
        {
            throw new NotSupportedException($"{Id} takes no voices from recordings.");
        }

        await own.CreateVoiceAsync(name, recording, cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    private IChatSpeechOutput OwnVoiceOf(ModelLease lease)
        => lease.As<IChatModel>().Service.Options.SpeechOutput ?? throw new NotSupportedException($"{Id} has no voice of its own.");

    /// <inheritdoc/>
    public int CountTokens(string text) => _countTokens?.Invoke(text) ?? (text.Length + CharactersPerToken - 1) / CharactersPerToken;

    /// <inheritdoc/>
    public async Task<int?> CountImageTokensAsync(ImageContent image, CancellationToken cancellationToken)
    {
        using var lease = await _host.AcquireAsync(Id, HostedModelKind.Chat, cancellationToken).ConfigureAwait(false);
        var service = lease.As<IChatModel>().Service;
        if (!service.SupportsImages)
        {
            return null;
        }

        try
        {
            return await Task.Run(() => Count([image]) - Count([]), cancellationToken).ConfigureAwait(false);
        }
        catch (Exception refused) when (refused is EngineException or NotSupportedException)
        {
            return null;
        }

        int Count(IReadOnlyList<ImageContent> images)
            => service.CountTokens(ChatRequestMapper.ToChatRequest(new ChatInput([new ChatInputMessage(ChatRole.User, "Image", images)], new SamplingSettings(), EnableThinking: false), _reasoningTemplate));
    }

    /// <inheritdoc/>
    public EngineMetricsSnapshot? GetMetrics()
    {
        foreach (var (name, instance) in _host.LoadedInstances())
        {
            if (name == Id && instance is IChatModel chat)
            {
                return chat.Engine.GetMetrics();
            }
        }

        return null;
    }

    /// <summary>Called by the host's loader for every new instance: learns the capabilities and the tokenizer.</summary>
    internal void OnInstanceLoaded(LoadedModel loaded)
    {
        if (loaded is not IChatModel instance)
        {
            return;
        }

        var template = instance.Model?.ChatTemplate;
        _reasoningTemplate = template?.Contains("<think>", StringComparison.Ordinal) == true
            || template?.Contains("enable_thinking", StringComparison.Ordinal) == true;
        var capabilities = TemplateCapabilities.From(template) | ModelCapabilities.Chat;
        if (instance.Service.SupportsImages)
        {
            capabilities |= ModelCapabilities.Vision;
        }

        if (instance.Service.SupportsAudio)
        {
            capabilities |= ModelCapabilities.AudioInput;
        }

        if (instance.Service.SupportsVideo)
        {
            capabilities |= ModelCapabilities.VideoInput;
        }

        if (instance.Service.Options.SpeechOutput is not null)
        {
            capabilities |= ModelCapabilities.SpeechOutput;
        }

        if (ChatSpeechConversation.Supports(instance.Service))
        {
            capabilities |= ModelCapabilities.SpeechConversation;
        }

        if (instance.Model is { HasDraftHead: true })
        {
            capabilities |= ModelCapabilities.DraftHead;
        }

        var tasks = instance.Model is { } model ? Runtime.RecognitionTasks.Read(model.Definition.SourceMetadata) : [];
        if (instance.Service.SupportsImages && instance.Model is { } recognizer
            && Runtime.RecognitionTasks.Recognizes(recognizer.Definition.Graphs.Keys.ToHashSet(StringComparer.Ordinal), recognizer.Definition.SourceMetadata))
        {
            capabilities |= ModelCapabilities.TextRecognition;
            RecognitionTasks = [.. tasks.Select(task => task.Key)];
        }
        else
        {
            RecognitionTasks = [];
        }

        Capabilities = capabilities;
        ContextLength = instance.Engine.ContextLength;
        KvCacheType = instance.Model is { } built ? FootprintEstimator.BuiltKvCacheType(built.Definition) : null;
        var tokenizer = instance.Service.Tokenizer;
        _countTokens = text => tokenizer.Encode(text, addSpecial: false, parseSpecial: false).Length;
        LoadStatus = null;
        _tracker = new LoadProgressTracker();
        _hasProgress = false;
        _changed();
    }

    /// <summary>A load log line: shown until structured progress arrives.</summary>
    internal void OnLoadMessage(string message)
    {
        if (_hasProgress)
        {
            return;
        }

        Publish(Runtime.LoadStatus.Message(message));
    }

    /// <summary>A structured progress report of the engine.</summary>
    internal void OnLoadProgress(Sharplight.Runtime.LoadProgress progress)
    {
        _hasProgress = true;
        Publish(_tracker.Report(progress));
    }

    /// <summary>
    /// Shows a load status: the engine reports per kernel and per uploaded tensor, so listeners and <see cref="IModelRuntime.ModelsChanged"/>
    /// hear about it at most about 15 times a second (the latest status), and at once when the load is done.
    /// </summary>
    private void Publish(LoadStatus status)
    {
        LoadStatus = status;
        _publish.Request();
        if (status.IsDone)
        {
            _publish.Flush();
        }
    }

    private void PublishNow()
    {
        if (LoadStatus is { } status)
        {
            LoadListener?.Report(status);
        }

        _changed();
    }

    /// <summary>Clears the load status when the instance is gone.</summary>
    public void OnHostChanged()
    {
        if (State is ResidentState.Ready or ResidentState.Busy or ResidentState.Loading)
        {
            return;
        }

        LoadStatus = null;
        _tracker = new LoadProgressTracker();
        _hasProgress = false;
    }

    /// <summary>Abandons a load in progress.</summary>
    public void Dispose()
    {
        Abandon.Cancel();
        _publish.Dispose();
    }

    private async IAsyncEnumerable<ChatStreamUpdate> StreamAsync(ChatInput input, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        ModelLease lease;
        try
        {
            lease = await _host.AcquireAsync(Id, HostedModelKind.Chat, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            lease = null!;
        }

        if (lease is null)
        {
            input.Voice?.Decline();
            yield return ChatStreamUpdate.Finished(new MessageStats { Finish = "cancelled" });
            yield break;
        }

        var holders = new SharedLease(lease);
        using (holders)
        {
            try
            {
                var instance = lease.As<IChatModel>();
                if (input.HasImages && !instance.Service.SupportsImages)
                {
                    yield return ChatStreamUpdate.Finished(new MessageStats { Finish = "error" }, $"{Id} has no vision tower the engine can run, so it cannot read images.");
                    yield break;
                }

                if (input.HasAudio && !instance.Service.SupportsAudio)
                {
                    yield return ChatStreamUpdate.Finished(new MessageStats { Finish = "error" }, $"{Id} has no audio tower the engine can run, so it cannot listen to recordings.");
                    yield break;
                }

                if (input.HasVideo && !instance.Service.SupportsVideo)
                {
                    yield return ChatStreamUpdate.Finished(new MessageStats { Finish = "error" }, $"{Id} cannot take video (it needs a video-capable vision tower and a video decoder), so it cannot watch videos.");
                    yield break;
                }

                var spoken = input.Voice is { } voice ? await BeginOwnVoiceAsync(instance, voice, holders, cancellationToken).ConfigureAwait(false) : null;
                await foreach (var update in StreamEngineAsync(instance, input, spoken, cancellationToken).ConfigureAwait(false))
                {
                    yield return update;
                }
            }
            finally
            {
                // A request that ended before its voice was attached (refused input, no voice of its own) has no audio.
                input.Voice?.Decline();
            }
        }
    }

    /// <summary>
    /// Starts the spoken answer of a request with a <see cref="ChatInput.Voice"/>: attaches its audio to the voice, which then holds the spoken answer and a
    /// share of the lease (the audio is decoded after the text, the model stays loaded until it was played). Declines when the model has no voice of its own
    /// or its voice fails to start (the answer is then only text).
    /// </summary>
    private static async Task<ChatSpokenAnswer?> BeginOwnVoiceAsync(IChatModel instance, ChatVoice voice, SharedLease holders, CancellationToken cancellationToken)
    {
        if (instance.Service.Options.SpeechOutput is not { } own)
        {
            voice.Decline();
            return null;
        }

        ChatSpokenAnswer answer;
        try
        {
            try
            {
                answer = await own.BeginAnswerAsync(voice.Name, cancellationToken: cancellationToken).ConfigureAwait(false);
            }
            catch (ArgumentException) when (voice.Name is not null)
            {
                // The chosen voice is gone (deleted from the voice library, or another model's): the answer is spoken in the model's default voice (#1205).
                answer = await own.BeginAnswerAsync(null, cancellationToken: cancellationToken).ConfigureAwait(false);
            }
        }
        catch (Exception failure) when (failure is not OutOfMemoryException)
        {
            voice.Decline(failure);
            return null;
        }

        voice.Attach(answer.ReadAudioAsync(), new SpokenAnswerHold(answer, holders.Share()));
        return answer;
    }

    private async IAsyncEnumerable<ChatStreamUpdate> StreamEngineAsync(IChatModel instance, ChatInput input, ChatSpokenAnswer? spoken, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var request = ChatRequestMapper.ToChatRequest(input, _reasoningTemplate);
        if (spoken is not null)
        {
            request = request with { Speech = spoken, N = 1 };
        }

        // Building the prompt (template, tokenization, grammar, image decoding and preprocessing) can take a while: not on the caller's thread.
        var run = await Task.Run(() =>
        {
            try
            {
                return instance.Service.Submit(request, cancellationToken);
            }
            catch
            {
                // Refused before generating: the spoken answer never completes on its own, so its audio ends here.
                spoken?.Dispose();
                throw;
            }
        }, CancellationToken.None).ConfigureAwait(false);
        await foreach (var chatEvent in run.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
        {
            if (chatEvent.Text is { Length: > 0 } content)
            {
                yield return ChatStreamUpdate.Content(content);
            }
            else if (chatEvent.Reasoning is { Length: > 0 } reasoning)
            {
                yield return ChatStreamUpdate.Reasoning(reasoning);
            }
            else if (chatEvent.ToolCall is { } call)
            {
                yield return new ChatStreamUpdate(ChatStreamKind.ToolCall, ChatRequestMapper.FormatToolCall(call.Name, call.ArgumentsJson));
            }
            else if (chatEvent.Finish is { } finish)
            {
                var stats = ChatRequestMapper.ToStats(chatEvent.Usage ?? default, chatEvent.Timings, finish);
                yield return ChatStreamUpdate.Finished(stats, chatEvent.Failure?.Message);
            }
        }
    }
}
