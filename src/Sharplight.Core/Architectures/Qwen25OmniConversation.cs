using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni as a spoken conversation (#1029) over a loaded thinker (a <see cref="TaskModel"/>): the turn-based <see cref="ChatSpeechConversation"/> over an engine of
/// its own (one slot, built on the first turn) and its own voice (<see cref="Qwen25OmniChatSpeech"/>: talker → streamed token2wav, loaded then). A hosted chat model
/// with its voice gets the same conversation over its serving engine instead (<see cref="ChatSpeechConversation.For"/>, #1193). The user's recording is one user
/// turn (after the release's speech system prompt); the thinker answers in text, then the talker speaks the answer from the thinker's hidden states and token2wav
/// decodes the codes in chunks while they are generated. <see cref="SpeechConversationOptions.TextSampling"/> is the thinker's (default greedy, as <c>generate</c>),
/// <see cref="SpeechConversationOptions.AudioSampling"/> the talker's (default the release's). Each call is a new conversation; one runs at a time.
/// </summary>
internal sealed class Qwen25OmniConversation : ISpeechConversation
{
    private readonly TaskModel _model;
    private readonly Qwen25OmniChatSpeech _speech;
    private readonly ChatSpeechConversation _conversation;
    private readonly Lock _gate = new();
    private (LlmModel Llm, InferenceEngine Engine, ModelService Service)? _chat;
    private bool _disposed;

    /// <summary>Creates the conversation; the thinker's engine is built on the first turn, the talker and token2wav are loaded then.</summary>
    /// <param name="model">The loaded thinker (a Qwen2.5-Omni chat model).</param>
    /// <param name="speech">Its own voice (owned by the conversation).</param>
    public Qwen25OmniConversation(TaskModel model, Qwen25OmniChatSpeech speech)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(speech);
        _model = model;
        _speech = speech;
        _conversation = new ChatSpeechConversation(Service, speech, TaskClientMetadata.For(model.Definition));
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata => _conversation.Metadata;

    /// <inheritdoc/>
    public int SampleRate => _conversation.SampleRate;

    /// <inheritdoc/>
    /// <remarks>One talker code: two mel frames of 240 samples.</remarks>
    public int FrameSamples => _conversation.FrameSamples;

    /// <inheritdoc/>
    public Task<SpeechConversationResult> RespondAsync(AudioBuffer input, SpeechConversationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _conversation.RespondAsync(input, options, cancellationToken);
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<SpeechConversationUpdate> RespondStreamingAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _conversation.RespondStreamingAsync(input, options, cancellationToken);
    }

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is not null ? null : serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
        }

        _speech.Dispose();
        if (_chat is { } chat)
        {
            chat.Engine.Dispose();
            chat.Llm.Dispose();
        }
    }

    private ModelService Service()
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_chat is { } chat)
            {
                return chat.Service;
            }

            var llm = new LlmModel(_model, leaveOpen: true);
            try
            {
                var engine = llm.CreateEngine(new ChatModelOptions { Slots = 1 });
                var service = new ModelService(engine, new ModelServiceOptions { ModelName = _model.Definition.Name });
                _chat = (llm, engine, service);
                return service;
            }
            catch
            {
                llm.Dispose();
                throw;
            }
        }
    }
}
