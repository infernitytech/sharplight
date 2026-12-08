using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>The whole-clip transcription of recognizers whose decoding is streaming.</summary>
internal static class StreamedTranscription
{
    /// <summary>
    /// Transcribes <paramref name="audio"/> by collecting the segments of <see cref="ISpeechRecognizer.TranscribeStreamingAsync"/> into one result,
    /// the text being the trimmed, non-empty segment texts joined by a space.
    /// </summary>
    /// <param name="recognizer">The recognizer, which also names the languages the options are resolved against.</param>
    /// <param name="audio">The clip.</param>
    /// <param name="options">The options, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    public static async Task<SpeechRecognitionResult> TranscribeAsync(ISpeechRecognizer recognizer, AudioBuffer audio, SpeechRecognitionOptions? options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(audio);
        options = SpeechLanguages.ResolveFor(recognizer, options ?? new SpeechRecognitionOptions());
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in recognizer.TranscribeStreamingAsync(audio, options, cancellationToken).ConfigureAwait(false))
        {
            segments.Add(segment);
        }

        string text = string.Join(" ", segments.Select(s => s.Text.Trim()).Where(t => t.Length > 0));
        return new SpeechRecognitionResult(text, options?.Language, segments, audio.Duration);
    }
}
