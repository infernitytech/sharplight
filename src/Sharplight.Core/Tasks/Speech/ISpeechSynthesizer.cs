using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// Speech synthesis (kind <see cref="Models.ModelKinds.SpeechSynthesis"/>): text in, audio out. Follows the task-client pattern of
/// every model kind (<see cref="ITaskClient"/>). Implementations come from architecture packages (<see cref="ITaskClientFactory"/>).
/// Not thread-safe: use one synthesizer per concurrent request.
/// </summary>
public interface ISpeechSynthesizer : ITaskClient
{
    /// <summary>The sample rate of the produced audio (e.g. 24000).</summary>
    public int SampleRate { get; }

    /// <summary>The voices the model offers (names for <see cref="SpeechSynthesisOptions.Voice"/>); empty for single-voice models.</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary>
    /// The language names a request accepts as <see cref="SpeechSynthesisOptions.Language"/> (lower case, alphabetical) for models that speak a long list of
    /// languages and take the language by name (OmniVoice: more than 600, Qwen3-TTS), so that a UI can offer the list; empty for the others.
    /// </summary>
    public IReadOnlyList<string> SupportedLanguages => [];

    /// <summary>
    /// The only values <see cref="SpeechSynthesisOptions.GuidanceScale"/> takes, ascending, for models distilled for a fixed set of guidance scales (Kyutai
    /// tts-1.6b-en_fr: 1 to 4 in steps of 0.5), so that a UI can offer just those; empty when any value works or the model has no guidance.
    /// </summary>
    public IReadOnlyList<float> GuidanceScales => [];

    /// <summary>Synthesizes the whole utterance.</summary>
    /// <param name="text">The text to speak.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops synthesis between decoding steps.</param>
    public Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Synthesizes the utterance, yielding consecutive audio chunks as soon as they are decoded (playback while generating). Each chunk is its own
    /// owner of pooled samples (docs/api/buffers.md, #1513): no buffer is reused across chunks, so a consumer may keep chunks (to concatenate
    /// them) and disposes each one when done with it.
    /// </summary>
    /// <param name="text">The text to speak.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops synthesis between decoding steps.</param>
    public IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default);

    /// <inheritdoc/>
    /// <remarks>
    /// The default synthesizes a short word with the default voice (<see cref="SpeechSynthesizerWarmUp"/>), which compiles every graph a request
    /// runs and runs the host code paths once; models that need a voice from the request compile on their first request instead.
    /// </remarks>
    Task ITaskClient.PrepareAsync(CancellationToken cancellationToken) => SpeechSynthesizerWarmUp.RunAsync(this, cancellationToken);
}
