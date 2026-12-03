using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>Default models and limits of the audio endpoints (the speech models a host serves, by the name clients pass as <c>model</c>).
/// The models are registered with <c>AddSharplightSpeechRecognizer</c>, <c>AddSharplightSpeechSynthesizer</c> and <c>AddSharplightSpeechConversation</c>; their <c>configure</c> callbacks and an instance registered in the container set the limits and defaults.
/// </summary>
public sealed class AudioApiOptions
{
    /// <summary>Speech recognizers by name.</summary>
    internal Dictionary<string, ISpeechRecognizer> Recognizers { get; } = new(StringComparer.Ordinal);

    /// <summary>Recognizer used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultRecognizer { get; set; }

    /// <summary>Speech synthesizers by name (<c>/v1/audio/speech</c>).</summary>
    internal Dictionary<string, ISpeechSynthesizer> Synthesizers { get; } = new(StringComparer.Ordinal);

    /// <summary>Synthesizer used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultSynthesizer { get; set; }

    /// <summary>Spoken-conversation models by name (<c>/v1/audio/conversation</c>).</summary>
    internal Dictionary<string, ISpeechConversation> Conversations { get; } = new(StringComparer.Ordinal);

    /// <summary>Conversation model used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultConversation { get; set; }

    /// <summary>
    /// How long a <c>/v1/audio/conversation</c> request (a recording or a WebSocket) waits for a free conversation of its model (a client runs one conversation at a
    /// time; a hosted model has <c>slots</c> clients) before it is refused with 429 <c>model_busy</c>; default 30 s. <see cref="TimeSpan.Zero"/> refuses at once,
    /// <see cref="Timeout.InfiniteTimeSpan"/> waits as long as the client does.
    /// </summary>
    public TimeSpan ConversationQueueTimeout { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>Longest live conversation (<c>/v1/audio/conversation</c> WebSocket) before the server ends it, or <see langword="null"/> (default) for no limit.</summary>
    public TimeSpan? MaxConversationDuration { get; set; }

    /// <summary>
    /// How long a live transcription (<c>/v1/audio/transcriptions</c> WebSocket) waits for a free recognizer of its model (a recognizer runs one live transcription at a
    /// time; uploaded files are not counted, the recognizer queues them between passes) before it is refused with 429 <c>model_busy</c>; default 30 s.
    /// <see cref="TimeSpan.Zero"/> refuses at once, <see cref="Timeout.InfiniteTimeSpan"/> waits as long as the client does.
    /// </summary>
    public TimeSpan LiveTranscriptionQueueTimeout { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>Longest live transcription (<c>/v1/audio/transcriptions</c> WebSocket) before the server ends its input, or <see langword="null"/> (default) for no limit.</summary>
    public TimeSpan? MaxLiveTranscriptionDuration { get; set; }

    /// <summary>
    /// How often a live session (conversation or transcription WebSocket) reports its audio to the request's audio quota (<see cref="ILiveAudioBudget"/>, #1177) and
    /// ends when it is used up; default 1 s. Without a budget nothing is reported.
    /// </summary>
    public TimeSpan LiveAudioReportInterval { get; set; } = TimeSpan.FromSeconds(1);

    /// <summary>Largest accepted request body (the uploaded audio).</summary>
    public long MaxRequestBodyBytes { get; set; } = 64 * 1024 * 1024;
}
