using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// A recognizer with a spoken-language identifier attached (<see cref="SpeechRecognizerExtensions.WithLanguageIdentifier"/>): a request without a language
/// to a model that needs one runs with the identified language; everything else goes to the inner recognizer unchanged. Disposing it disposes the inner
/// recognizer, not the identifier.
/// </summary>
internal sealed class LanguageIdentifyingRecognizer(ISpeechRecognizer inner, ISpokenLanguageIdentifier identifier) : ISpeechRecognizer
{
    /// <inheritdoc />
    public TaskClientMetadata Metadata => inner.Metadata;

    /// <inheritdoc />
    public int SampleRate => inner.SampleRate;

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedLanguages => inner.SupportedLanguages;

    /// <inheritdoc/>
    /// <remarks>True when the inner recognizer detects the language itself or the identifier knows one of its languages.</remarks>
    public bool CanDetectLanguage => inner.CanDetectLanguage || inner.SupportedLanguages.Any(l => SpeechLanguages.TryMatch(l, identifier.Languages, out _));

    /// <inheritdoc/>
    public bool CanTranslate => inner.CanTranslate;

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is null && serviceType == typeof(ISpokenLanguageIdentifier) ? identifier : inner.GetService(serviceType, serviceKey);
    }

    /// <inheritdoc />
    public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var resolved = await WithLanguageAsync(audio, options, cancellationToken).ConfigureAwait(false);
        return await inner.TranscribeAsync(audio, resolved, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var resolved = await WithLanguageAsync(audio, options, cancellationToken).ConfigureAwait(false);
        await foreach (var segment in inner.TranscribeStreamingAsync(audio, resolved, cancellationToken).ConfigureAwait(false))
        {
            yield return segment;
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// Without a language the audio is held back until <see cref="LiveTranscriptionOptions.LanguageIdentificationWindow"/> of speech arrived; the identified
    /// language then holds for the whole stream (#2876).
    /// </remarks>
    public IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        return NeedsLanguage(options)
            ? LiveLanguageIdentification.TranscribeAsync(inner, identifier, audio, options, cancellationToken)
            : inner.TranscribeLiveAsync(audio, options, cancellationToken);
    }

    /// <inheritdoc />
    /// <remarks>Prepares the inner recognizer, then the identifier.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        await inner.PrepareAsync(cancellationToken).ConfigureAwait(false);
        await identifier.PrepareAsync(cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public void Dispose() => inner.Dispose();

    // Whether the request names no language, does not translate and the inner recognizer cannot detect the language itself (unless the identifier knows none
    // of its languages: the inner recognizer then fails the request as before).
    private bool NeedsLanguage(SpeechRecognitionOptions? options)
        => SpeechLanguages.Normalize(options?.Language) is null && options?.Translate != true && inner.RequiresLanguage && CanDetectLanguage;

    // The request with the identified language when it needs one (NeedsLanguage).
    private async Task<SpeechRecognitionOptions?> WithLanguageAsync(AudioBuffer audio, SpeechRecognitionOptions? options, CancellationToken cancellationToken)
    {
        if (!NeedsLanguage(options))
        {
            return options;
        }

        var identified = await identifier.IdentifyAsync(audio, new SpokenLanguageIdentificationOptions { Candidates = inner.SupportedLanguages, TopK = 1 },
            cancellationToken).ConfigureAwait(false);
        return (options ?? new SpeechRecognitionOptions()) with { Language = identified.Language };
    }
}
