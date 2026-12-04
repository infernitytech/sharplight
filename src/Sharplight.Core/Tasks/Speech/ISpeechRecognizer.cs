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
