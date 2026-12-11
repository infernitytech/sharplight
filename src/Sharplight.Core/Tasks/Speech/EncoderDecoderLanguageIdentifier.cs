using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// The <see cref="ISpokenLanguageIdentifier"/> of a multilingual encoder-decoder recognizer that detects the language (Whisper, #2877), handed out by
/// its <see cref="ITaskClient.GetService"/>: the encoder over the recording's first window and one decoder step from the start token, then the softmax
/// over the language tokens (or the request's candidates) — the step the recognizer's own detection takes the argmax of. Shares the recognizer's
/// network and its one-request-at-a-time gate; the recognizer owns it, so <see cref="Dispose"/> does nothing.
/// </summary>
internal sealed class EncoderDecoderLanguageIdentifier : ISpokenLanguageIdentifier
{
    private readonly EncoderDecoderSpeechRecognizer _recognizer;

    public EncoderDecoderLanguageIdentifier(EncoderDecoderSpeechRecognizer recognizer)
    {
        _recognizer = recognizer;
    }

    public TaskClientMetadata Metadata => _recognizer.Metadata;

    public int SampleRate => _recognizer.SampleRate;

    public IReadOnlyList<string> Languages => _recognizer.LanguageTokenCodes;

    /// <inheritdoc/>
    /// <remarks>The encoder's window (30 s for Whisper); reading it compiles the recognizer's network when no request did yet.</remarks>
    public TimeSpan MaxDuration => _recognizer.LanguageWindow;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, this, _recognizer);

    public async Task<SpokenLanguageIdentification> IdentifyAsync(AudioBuffer audio, SpokenLanguageIdentificationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        options ??= new SpokenLanguageIdentificationOptions();
        ArgumentOutOfRangeException.ThrowIfNegative(options.TopK, nameof(options));
        var languages = Languages;
        var candidates = SpokenLanguageRanking.Candidates(options.Candidates, languages);
        var logits = await _recognizer.LanguageLogitsAsync(audio, cancellationToken).ConfigureAwait(false);
        return new SpokenLanguageIdentification(SpokenLanguageRanking.Rank(logits, languages, candidates, options.TopK));
    }

    public void Dispose()
    {
    }
}
