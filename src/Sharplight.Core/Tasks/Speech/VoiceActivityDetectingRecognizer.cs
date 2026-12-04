using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// A recognizer with a voice activity detector attached (<see cref="SpeechRecognizerExtensions.WithVoiceActivityDetector"/>): requests with
/// <see cref="SpeechRecognitionOptions.VoiceActivity"/> are pre-segmented by the detector, everything else goes to the inner recognizer unchanged.
/// Disposing it disposes the inner recognizer, not the detector.
/// </summary>
internal sealed class VoiceActivityDetectingRecognizer(ISpeechRecognizer inner, IVoiceActivityDetector detector) : ISpeechRecognizer
{
    /// <inheritdoc />
    public TaskClientMetadata Metadata => inner.Metadata;

    /// <inheritdoc />
    public int SampleRate => inner.SampleRate;

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedLanguages => inner.SupportedLanguages;

    /// <inheritdoc/>
    public bool CanDetectLanguage => inner.CanDetectLanguage;

    /// <inheritdoc/>
    public bool CanTranslate => inner.CanTranslate;

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is null && serviceType == typeof(IVoiceActivityDetector) ? detector : inner.GetService(serviceType, serviceKey);
    }

    /// <inheritdoc />
    public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (options?.VoiceActivity is null)
        {
            return await inner.TranscribeAsync(audio, options, cancellationToken).ConfigureAwait(false);
        }

        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken).ConfigureAwait(false))
        {
            segments.Add(segment);
        }

        return new SpeechRecognitionResult(string.Concat(segments.Select(s => s.Text)).Trim(), segments.FirstOrDefault(s => s.Language is not null)?.Language ?? options.Language,
            segments, audio.Duration);
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var segments = options?.VoiceActivity is null
            ? inner.TranscribeStreamingAsync(audio, options, cancellationToken)
            : VoiceActivityPresegmentation.TranscribeAsync(inner, detector, audio, options, cancellationToken);
        await foreach (var segment in segments.ConfigureAwait(false))
        {
            yield return segment;
        }
    }

    /// <inheritdoc />
    public IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
        => inner.TranscribeLiveAsync(audio, options, cancellationToken);

    /// <inheritdoc />
    /// <remarks>Prepares the inner recognizer, then the detector (its requests run through both; #1468).</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        await inner.PrepareAsync(cancellationToken).ConfigureAwait(false);
        await detector.PrepareAsync(cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public void Dispose() => inner.Dispose();
}
