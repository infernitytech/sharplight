using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>
/// The warm-up of <see cref="ISpeechRecognizer"/>'s default <see cref="Tasks.ITaskClient.PrepareAsync"/> (#1463): a short silent request
/// through the recognizer's own request path. Recognizers compile their graphs on the first request (the encoder's window, the decoder's
/// steps, the log-mel front end), which made the first request after a load several seconds slower than a warm one (canary-180m-flash
/// on Metal: 5 s vs 55 ms); a silent second does all of it at load instead.
/// </summary>
internal static class SpeechRecognizerWarmUp
{
    /// <summary>The length of the silent recording.</summary>
    public static TimeSpan Duration { get; } = TimeSpan.FromSeconds(1);

    /// <summary>
    /// The warm-up request's settings: the defaults, or with a language (English if supported, else the first) for models that need one
    /// (<see cref="ISpeechRecognizer.RequiresLanguage"/>, #1462: Canary, Cohere Transcribe), which fail requests without one.
    /// </summary>
    /// <param name="recognizer">The recognizer to warm up.</param>
    internal static SpeechRecognitionOptions? Options(ISpeechRecognizer recognizer)
        => recognizer.RequiresLanguage
            ? new SpeechRecognitionOptions
            {
                Language = SpeechLanguages.TryMatch("en", recognizer.SupportedLanguages, out string? english) ? english : recognizer.SupportedLanguages[0],
            }
            : null;

    /// <summary>Transcribes <see cref="Duration"/> of silence with <paramref name="recognizer"/> and drops the result.</summary>
    /// <param name="recognizer">The recognizer to warm up.</param>
    /// <param name="cancellationToken">Stops the warm-up.</param>
    public static async Task RunAsync(ISpeechRecognizer recognizer, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        int rate = recognizer.SampleRate;
        var samples = AudioBuffer.RentSamples(BufferPool.Shared, (int)(rate * Duration.TotalSeconds));
        samples.Span.Clear();
        using var silence = new AudioBuffer(samples, rate, 1);
        await recognizer.TranscribeAsync(silence, Options(recognizer), cancellationToken).ConfigureAwait(false);
    }
}
