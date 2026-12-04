using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// A chat model that hears recordings and speaks in its own voice as a turn-based spoken conversation (#1029, #1193): an <see cref="ISpeechConversation"/> over a
/// <see cref="ModelService"/> with audio input (<see cref="ModelService.SupportsAudio"/>) and a voice of its own (<see cref="ModelServiceOptions.SpeechOutput"/>:
/// Qwen2.5-Omni's talker, MiniCPM-o's TTS). The user's recording is one user turn; the model answers in text on the service's engine (batched with its chat
/// requests), and its voice speaks the answer. Unlike a full-duplex model the reply starts when the user's audio has ended: <see cref="RespondAsync"/> returns
/// silence for the input's length followed by the reply (the input's timeline), <see cref="RespondStreamingAsync"/> the reply's chunks with times from the end
/// of the input. <see cref="SpeechConversationOptions.ListenAfter"/> and <see cref="SpeechConversationOptions.ChunkFrames"/> do not apply (chunks follow the voice's
/// decoder); <see cref="SpeechConversationOptions.TextSampling"/> is the answer's (left at its defaults: greedy), <see cref="SpeechConversationOptions.AudioSampling"/>
/// the voice's where it samples (Qwen2.5-Omni's talker; default the release's), <see cref="SpeechConversationOptions.Voice"/> one of the voice's
/// (<see cref="IChatSpeechOutput.GetVoicesAsync"/>). Each call is a new conversation; one runs at a time per object. The object does not own the service.
/// </summary>
public sealed class ChatSpeechConversation : ISpeechConversation
{
    /// <summary>The most answer tokens of one turn.</summary>
    public const int MaxAnswerTokens = 1024;

    private static readonly ConditionalWeakTable<ModelService, ChatSpeechConversation> s_shared = [];

    private readonly Func<ModelService> _service;
    private readonly IChatSpeechOutput _voice;
    private readonly SemaphoreSlim _turn = new(1, 1);

    /// <summary>Creates the conversation over a chat service that hears recordings and speaks (<see cref="Supports"/>).</summary>
    /// <param name="service">The chat service; the caller keeps ownership.</param>
    /// <param name="metadata">The client's metadata, or <see langword="null"/> for the service's model name.</param>
    /// <exception cref="NotSupportedException">The service takes no audio or has no voice of its own.</exception>
    public ChatSpeechConversation(ModelService service, TaskClientMetadata? metadata = null)
        : this(() => service, Voice(service), metadata ?? new TaskClientMetadata(Models.ModelKinds.TextGeneration, service.ModelName, ""))
    {
    }

    /// <summary>Creates the conversation over a service built on the first turn (an architecture's own conversation client that owns the engine).</summary>
    internal ChatSpeechConversation(Func<ModelService> service, IChatSpeechOutput voice, TaskClientMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentNullException.ThrowIfNull(voice);
        ArgumentNullException.ThrowIfNull(metadata);
        _service = service;
        _voice = voice;
        Metadata = metadata;
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    /// <remarks>The voice's rate (<see cref="IChatSpeechOutput.SampleRate"/>); chunks at another rate are resampled to it.</remarks>
    public int SampleRate => _voice.SampleRate;

    /// <inheritdoc/>
    /// <remarks>20 ms (Qwen2.5-Omni: one talker code, two mel frames of 240 samples at 24 kHz); updates hold whole decoder windows.</remarks>
    public int FrameSamples => SampleRate / 50;

    /// <summary>Whether <paramref name="service"/> can hold a spoken conversation: it takes audio input and has a voice of its own.</summary>
    /// <param name="service">The chat service.</param>
    public static bool Supports(ModelService service)
    {
        ArgumentNullException.ThrowIfNull(service);
        return service.SupportsAudio && service.Options.SpeechOutput is not null;
    }

    /// <summary>
    /// The conversation of <paramref name="service"/>, one per service while it lives (so a host's conversations of one chat model take turns, and callers can
    /// share it without owning it).
    /// </summary>
    /// <param name="service">A chat service that <see cref="Supports"/> conversations.</param>
    /// <param name="metadata">The metadata of a new conversation, or <see langword="null"/> for the service's model name.</param>
    /// <exception cref="NotSupportedException">The service takes no audio or has no voice of its own.</exception>
    public static ChatSpeechConversation For(ModelService service, TaskClientMetadata? metadata = null)
    {
        ArgumentNullException.ThrowIfNull(service);
        _ = Voice(service);
        return s_shared.GetValue(service, s => new ChatSpeechConversation(s, metadata));
    }

    /// <inheritdoc/>
    public async Task<SpeechConversationResult> RespondAsync(AudioBuffer input, SpeechConversationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        int rate = SampleRate;
        int lead = (int)Math.Round(input.Duration.TotalSeconds * rate);
        var samples = new List<float>(lead);
        samples.AddRange(new float[lead]);
        var words = new List<SpeechConversationText>();
        await foreach (var update in RespondStreamingAsync(One(input), options, cancellationToken).ConfigureAwait(false))
        {
            samples.AddRange(update.Audio.Samples.Span);
            words.AddRange(update.Words);
        }

        return new SpeechConversationResult(new AudioBuffer(samples.ToArray(), rate), string.Concat(words.Select(w => w.Text)).Trim(), words);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The input is gathered whole before the model answers (the reply starts when it ends). The answer's text comes with the first chunk (all of it, at the
    /// input's end); the chunks' times continue from there.
    /// </remarks>
    public async IAsyncEnumerable<SpeechConversationUpdate> RespondStreamingAsync(IAsyncEnumerable<AudioBuffer> input, SpeechConversationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        options ??= new SpeechConversationOptions();
        var recording = await Gather(input, cancellationToken).ConfigureAwait(false);
        await _turn.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var service = await Task.Run(_service, cancellationToken).ConfigureAwait(false);
            using var answer = await BeginAnswerAsync(options, cancellationToken).ConfigureAwait(false);
            var request = new ChatRequest
            {
                Messages = [new ChatTurn("user", Parts: [ChatPart.FromAudio(AudioData.FromSamples(recording))])],
                Sampling = Defaults(options.TextSampling) ? SamplingOptions.Greedy with { Seed = options.TextSampling.Seed } : options.TextSampling,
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
                    throw e.Failure ?? new InvalidOperationException("The model's answer failed.");
                }
            }

            int rate = SampleRate;
            long produced = 0;
            await foreach (var chunk in answer.ReadAudioAsync(cancellationToken).ConfigureAwait(false))
            {
                var mono = chunk.ConvertTo(rate, 1);
                yield return new SpeechConversationUpdate(mono, produced == 0 ? words : [], start + TimeSpan.FromSeconds((double)produced / rate));
                produced += mono.FrameCount;
            }

            if (produced == 0 && words.Count > 0)
            {
                yield return new SpeechConversationUpdate(new AudioBuffer(Array.Empty<float>(), rate), words, start);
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
        return serviceKey is null && serviceType.IsInstanceOfType(this) ? this : null;
    }

    /// <summary>Nothing to release: the conversation owns neither the service nor its voice.</summary>
    public void Dispose()
    {
    }

    // The text's sampling when the caller left it at its defaults (only a seed): a greedy answer (as transformers' generate).
    private static bool Defaults(SamplingOptions sampling) => sampling with { Seed = null } == new SamplingOptions();

    private ValueTask<ChatSpokenAnswer> BeginAnswerAsync(SpeechConversationOptions options, CancellationToken cancellationToken)
        => _voice is ISampledChatSpeechOutput sampled
            ? sampled.BeginAnswerAsync(options.Voice, options.AudioSampling, cancellationToken)
            : _voice.BeginAnswerAsync(options.Voice, cancellationToken: cancellationToken);

    private static IChatSpeechOutput Voice(ModelService service)
    {
        ArgumentNullException.ThrowIfNull(service);
        return Supports(service)
            ? service.Options.SpeechOutput!
            : throw new NotSupportedException($"The model '{service.ModelName}' cannot hold a spoken conversation: it needs audio input and a voice of its own.");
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
