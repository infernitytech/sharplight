using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// Speech recognition (kind <see cref="Models.ModelKinds.SpeechRecognition"/>): audio in, text with timestamps out. Follows the
/// task-client pattern of every model kind (<see cref="ITaskClient"/>); corresponds to Microsoft.Extensions.AI's
/// <c>ISpeechToTextClient</c>. Implementations come from architecture packages (<see cref="ITaskClientFactory"/>). Not thread-safe:
/// use one recognizer per concurrent stream.
/// </summary>
public interface ISpeechRecognizer : ITaskClient
{
    /// <summary>The sample rate the model consumes (e.g. 16000); audio at other rates is resampled.</summary>
    public int SampleRate { get; }

    /// <summary>
    /// The languages a request can name (<see cref="SpeechRecognitionOptions.Language"/>), as the model's own codes or locales; BCP-47 variants
    /// and English names of them are accepted too (<see cref="SpeechLanguages.TryMatch"/>). Empty when the model takes no language (a request's
    /// language is then only reported back).
    /// </summary>
    public IReadOnlyList<string> SupportedLanguages => [];

    /// <summary>
    /// Whether the model detects the spoken language when a request names none. A model that cannot, but supports several languages
    /// (<see cref="RequiresLanguage"/>: Canary, Cohere Transcribe), fails such a request instead of assuming one.
    /// </summary>
    public bool CanDetectLanguage => false;

    /// <summary>
    /// Whether a request must name its language (<see cref="SpeechRecognitionOptions.Language"/>) unless it translates into English: the model
    /// cannot detect it and supports more than one (<see cref="SpeechLanguages.Resolve"/>).
    /// </summary>
    public bool RequiresLanguage => !CanDetectLanguage && SupportedLanguages.Count > 1;

    /// <summary>
    /// Whether the model translates into English (<see cref="SpeechRecognitionOptions.Translate"/>): Whisper-style models with a translate task
    /// token, Canary. A request that asks a model without it to translate fails with <see cref="NotSupportedException"/>.
    /// </summary>
    public bool CanTranslate => false;

    /// <summary>Recognizes a whole recording.</summary>
    /// <param name="audio">The audio, any rate and channel count.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops recognition between decoding steps.</param>
    public Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>Recognizes a recording, yielding segments as soon as they are final (long recordings are processed window by window).</summary>
    /// <param name="audio">The audio, any rate and channel count.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops recognition between decoding steps.</param>
    public IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Transcribes live audio as it arrives (a microphone, a call): the audio comes in buffers of any length, rate and channel count, and the text comes back while
    /// the audio is still running, as <see cref="SpeechRecognitionUpdateKind.Partial"/> updates (text that may still change) and
    /// <see cref="SpeechRecognitionUpdateKind.Final"/> updates (confirmed text). When <paramref name="audio"/> ends, the rest is confirmed and the enumeration ends.
    /// Streaming models step through the audio frame by frame (Kyutai STT) or chunk by chunk (Nemotron ASR streaming's cache-aware encoder). Every other recognizer gets the default implementation: it re-decodes the audio after the
    /// last confirmed segment every <see cref="LiveTranscriptionOptions.UpdateInterval"/> and confirms the words that <see cref="LiveTranscriptionOptions.AgreementPasses"/>
    /// consecutive passes agree on (whisper_streaming's local agreement). Settings: <see cref="SpeechRecognitionOptions.Live"/>.
    /// </summary>
    /// <param name="audio">The audio, in order.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops recognition between decoding steps; the enumeration ends.</param>
    public IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
        => LiveTranscription.ReDecodeAsync(this, audio, options, cancellationToken);

    /// <inheritdoc/>
    /// <remarks>
    /// The default transcribes one second of silence with the default options (<see cref="SpeechRecognizerWarmUp"/>), which compiles every
    /// graph a request runs (front end, encoder, decoder) and runs the host code paths once.
    /// </remarks>
    Task ITaskClient.PrepareAsync(CancellationToken cancellationToken) => SpeechRecognizerWarmUp.RunAsync(this, cancellationToken);
}
