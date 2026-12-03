using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni as a spoken conversation (#1029): a turn-based <see cref="ISpeechConversation"/> over the thinker (a chat model) and its own voice
/// (<see cref="Qwen25OmniChatSpeech"/>: talker → streamed token2wav). The user's recording is one user turn (after the release's speech system prompt); the
/// thinker answers in text, then the talker speaks the answer from the thinker's hidden states and token2wav decodes the codes in chunks while they are generated.
/// Unlike a full-duplex model the reply starts when the user's audio has ended: <see cref="RespondAsync"/> returns silence for the input's length followed by
/// the reply (the input's timeline), <see cref="RespondStreamingAsync"/> the reply's chunks with times from the end of the input.
/// <see cref="SpeechConversationOptions.ListenAfter"/> and <see cref="SpeechConversationOptions.ChunkFrames"/> do not apply (chunks follow token2wav's windows,
/// <see cref="Qwen25OmniToken2WavStream"/>); <see cref="SpeechConversationOptions.TextSampling"/> is the thinker's (default greedy, as <c>generate</c>),
/// <see cref="SpeechConversationOptions.AudioSampling"/> the talker's (default the release's). Each call is a new conversation; one runs at a time.
/// </summary>
internal sealed class Qwen25OmniConversation : ISpeechConversation
{
    /// <summary>The most answer tokens of one turn (the thinker's; the talker then speaks them all).</summary>
    public const int MaxAnswerTokens = 1024;

    private readonly TaskModel _model;
    private readonly Qwen25OmniChatSpeech _speech;
    private readonly SemaphoreSlim _turn = new(1, 1);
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
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate => 24000;

    /// <inheritdoc/>
    /// <remarks>One talker code: two mel frames of 240 samples.</remarks>
    public int FrameSamples => 480;

    /// <inheritdoc/>
    public async Task<SpeechConversationResult> RespondAsync(AudioBuffer input, SpeechConversationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        int lead = (int)Math.Round(input.Duration.TotalSeconds * SampleRate);
        var samples = new List<float>(lead);
        samples.AddRange(new float[lead]);
        var words = new List<SpeechConversationText>();
        await foreach (var update in RespondStreamingAsync(One(input), options, cancellationToken).ConfigureAwait(false))
        {
            samples.AddRange(update.Audio.Samples.Span);
            words.AddRange(update.Words);
        }

        return new SpeechConversationResult(new AudioBuffer(samples.ToArray(), SampleRate), string.Concat(words.Select(w => w.Text)).Trim(), words);
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<SpeechConversationUpdate> RespondStreamingAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= new SpeechConversationOptions();
        var recording = await Gather(input, cancellationToken).ConfigureAwait(false);
        await _turn.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var service = await Task.Run(Service, cancellationToken).ConfigureAwait(false);
            using var answer = await _speech.BeginAnswerAsync(options.Voice, TalkerSampling(options.AudioSampling), cancellationToken).ConfigureAwait(false);
            var request = new ChatRequest
            {
                Messages = [new ChatTurn("user", Parts: [ChatPart.FromAudio(AudioData.FromSamples(recording))])],
                Sampling = Defaults(options.TextSampling) ? SamplingOptions.Greedy : options.TextSampling,
                MaxTokens = MaxAnswerTokens,
                Speech = answer,
            };
            var run = service.Submit(request, cancellationToken);
            var start = recording.Duration;
            var words = new List<SpeechConversationText>();
            await foreach (var e in run.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                if (e.Text is { Length: > 0 } text)
                {
                    words.Add(new SpeechConversationText(text, start));
                }
                else if (e.Finish == FinishReason.Error)
                {
                    throw e.Failure ?? new InvalidOperationException("The thinker's answer failed.");
                }
            }

            long produced = 0;
            await foreach (var chunk in answer.ReadAudioAsync(cancellationToken).ConfigureAwait(false))
            {
                var mono = chunk.ToMono();
                yield return new SpeechConversationUpdate(mono, produced == 0 ? words : [], start + TimeSpan.FromSeconds((double)produced / SampleRate));
                produced += mono.FrameCount;
            }

            if (produced == 0 && words.Count > 0)
            {
                yield return new SpeechConversationUpdate(new AudioBuffer(Array.Empty<float>(), SampleRate), words, start);
            }
        }
        finally
        {
            _turn.Release();
        }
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

    // The thinker's sampling when the caller left it at its defaults (only a seed): generate's greedy answer.
    private static bool Defaults(SamplingOptions sampling) => sampling with { Seed = null } == new SamplingOptions();

    // The talker's sampling: the release's (with the caller's seed) when left at its defaults.
    private static SamplingOptions? TalkerSampling(SamplingOptions requested)
        => !Defaults(requested) ? requested : requested.Seed is { } seed ? new SamplingOptions
        {
            Temperature = 0.9f, TopK = 40, TopP = 0.8f, MinP = 0f, RepetitionPenalty = 1.05f, Seed = seed,
        } : null;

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

    private static async Task<AudioBuffer> Gather(IAsyncEnumerable<AudioBuffer> input, CancellationToken cancellationToken)
    {
        var samples = new List<float>();
        int rate = 0;
        await foreach (var buffer in input.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            var mono = buffer.ToMono();
            if (rate == 0)
            {
                rate = mono.SampleRate;
            }
            else if (mono.SampleRate != rate)
            {
                mono = mono.Resample(rate);
            }

            samples.AddRange(mono.Samples.Span);
        }

        if (samples.Count == 0)
        {
            throw new ArgumentException("The user's audio is empty.", nameof(input));
        }

        return new AudioBuffer(samples.ToArray(), rate);
    }

    private static async IAsyncEnumerable<AudioBuffer> One(AudioBuffer buffer)
    {
        await Task.CompletedTask.ConfigureAwait(false);
        yield return buffer;
    }
}
