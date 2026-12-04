namespace Sharplight.Speech;

/// <summary>
/// The warm-up of <see cref="ISpeechSynthesizer"/>'s default <see cref="Tasks.ITaskClient.PrepareAsync"/> (#1468): a short fixed text through the
/// synthesizer's own request path with the default voice. Synthesizers compile their graphs on the first request (Kokoro's text and acoustic
/// graphs, Pocket TTS's step, flow and codec graphs, the talker sessions of the autoregressive models), which made the first request after a
/// load seconds slower than a warm one (Kokoro on the CPU: 10.9 s against 4.6 s for the same sentence); one short word does all of it at load.
/// </summary>
internal static class SpeechSynthesizerWarmUp
{
    /// <summary>The text spoken.</summary>
    public const string Text = "Hello.";

    /// <summary>
    /// Synthesizes <see cref="Text"/> with <paramref name="synthesizer"/>'s default voice and drops the audio. Models that cannot speak without a
    /// voice from the request (cloning-only checkpoints such as CosyVoice 3, F5-TTS, OmniVoice or the Qwen3-TTS Base models) reject the request
    /// before running anything; they are left to compile on their first request.
    /// </summary>
    /// <param name="synthesizer">The synthesizer to warm up.</param>
    /// <param name="cancellationToken">Stops the warm-up.</param>
    public static async Task RunAsync(ISpeechSynthesizer synthesizer, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(synthesizer);
        try
        {
            using var result = await synthesizer.SynthesizeAsync(Text, null, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception error) when (error is ArgumentException or InvalidOperationException or NotSupportedException
            && error is not ObjectDisposedException && !cancellationToken.IsCancellationRequested)
        {
            // Needs a voice the warm-up cannot give: the first real request compiles instead.
        }
    }
}
