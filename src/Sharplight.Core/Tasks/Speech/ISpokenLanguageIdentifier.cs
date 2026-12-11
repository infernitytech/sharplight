using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// Spoken-language identification (kind <see cref="Models.ModelKinds.SpokenLanguageIdentification"/>): speech in, its language out, ranked with probabilities.
/// A small dedicated model (SpeechBrain's ECAPA-TDNN VoxLingua107, 107 languages, ~20 M parameters) instead of a pass of a multilingual recognizer, for
/// example the language of a request to a recognizer that needs one (<see cref="ISpeechRecognizer.RequiresLanguage"/>: Canary, Nemotron, ...; see
/// <see cref="SpeechRecognizerExtensions.WithLanguageIdentifier"/>). Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>).
/// The calls run off the caller's thread. Not thread-safe: use one identifier per concurrent request.
/// </summary>
public interface ISpokenLanguageIdentifier : ITaskClient
{
    /// <summary>The sample rate the identifier analyzes (audio is converted to mono at this rate first).</summary>
    public int SampleRate { get; }

    /// <summary>The languages the model tells apart, as ISO 639 codes (mostly two letters, e.g. <c>en</c>, <c>de</c>, <c>haw</c>), in the model's class order.</summary>
    public IReadOnlyList<string> Languages { get; }

    /// <summary>The longest stretch of audio one request analyzes; a longer recording is analyzed from its start up to this length.</summary>
    public TimeSpan MaxDuration { get; }

    /// <summary>Identifies the spoken language of a recording.</summary>
    /// <param name="audio">The audio, any rate and channel count. Leading or trailing silence does little harm; a recording of several languages gets the dominant one.</param>
    /// <param name="options">Request settings (the candidate languages, how many results), or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops the request before the model runs.</param>
    /// <returns>The languages, most probable first.</returns>
    /// <exception cref="ArgumentException"><see cref="SpokenLanguageIdentificationOptions.Candidates"/> names no language of the model.</exception>
    public Task<SpokenLanguageIdentification> IdentifyAsync(AudioBuffer audio, SpokenLanguageIdentificationOptions? options = null,
        CancellationToken cancellationToken = default);

    /// <inheritdoc/>
    /// <remarks>The default identifies one second of silence, so the model's graph is compiled and run once at load.</remarks>
    async Task ITaskClient.PrepareAsync(CancellationToken cancellationToken)
        => await IdentifyAsync(new AudioBuffer(new float[SampleRate], SampleRate, 1), new SpokenLanguageIdentificationOptions { TopK = 1 }, cancellationToken).ConfigureAwait(false);
}
