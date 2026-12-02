namespace Sharplight.Speech;

/// <summary>
/// One update of a live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>). The transcript is the concatenation of the <see cref="Text"/> of every
/// <see cref="SpeechRecognitionUpdateKind.Final"/> update followed by the latest <see cref="SpeechRecognitionUpdateKind.Partial"/> text; texts keep the leading whitespace that
/// separates them from what precedes them (the first final text of a stream starts without it).
/// </summary>
public sealed record SpeechRecognitionUpdate
{
    /// <summary>Whether the text is confirmed (<see cref="SpeechRecognitionUpdateKind.Final"/>) or may still change (<see cref="SpeechRecognitionUpdateKind.Partial"/>).</summary>
    public required SpeechRecognitionUpdateKind Kind { get; init; }

    /// <summary>For a final update the confirmed text, for a partial update the whole unconfirmed text after the last final update (possibly empty).</summary>
    public required string Text { get; init; }

    /// <summary>Start of the text from the beginning of the stream (the time of the stream's first sample).</summary>
    public TimeSpan Start { get; init; }

    /// <summary>End of the text from the beginning of the stream.</summary>
    public TimeSpan End { get; init; }

    /// <summary>
    /// The words of <see cref="Text"/> with their times from the beginning of the stream; empty when the text is. Recognizers that give no word times spread a segment's time
    /// over its words by their length.
    /// </summary>
    public IReadOnlyList<WordTiming> Words { get; init; } = [];

    /// <summary>Language of the text (ISO 639-1), given or detected; <see langword="null"/> when unknown.</summary>
    public string? Language { get; init; }

    /// <summary>The audio received so far when the update was made, from the beginning of the stream (the update's latency is this less <see cref="End"/>).</summary>
    public TimeSpan Received { get; init; }
}
