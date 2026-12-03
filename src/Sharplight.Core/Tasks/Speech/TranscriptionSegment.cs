namespace Sharplight.Speech;

/// <summary>A contiguous piece of recognized speech.</summary>
public sealed record TranscriptionSegment
{
    /// <summary>Start time from the beginning of the audio.</summary>
    public required TimeSpan Start { get; init; }

    /// <summary>End time from the beginning of the audio.</summary>
    public required TimeSpan End { get; init; }

    /// <summary>The recognized text (or its translation, see <see cref="SpeechRecognitionOptions.Translate"/>).</summary>
    public required string Text { get; init; }

    /// <summary>Language of the segment (ISO 639-1, e.g. <c>en</c>), given or detected; <see langword="null"/> when unknown.</summary>
    public string? Language { get; init; }

    /// <summary>The speaker of the segment (a label such as <c>0</c> or <c>Speaker 1</c>) for models that tell speakers apart (diarization); <see langword="null"/> otherwise.</summary>
    public string? Speaker { get; init; }

    /// <summary>Per-word timings when <see cref="TimestampGranularity.Word"/> was requested and supported; otherwise empty.</summary>
    public IReadOnlyList<WordTiming> Words { get; init; } = [];

    /// <summary>
    /// The decoded token ids of the segment as the model produced them (text tokens, and for models with timestamp tokens the segment's
    /// opening and closing timestamps); empty when the model does not decode tokens. Internal: recognizers use it to condition later windows and to
    /// align words, parity tests to compare with reference implementations.
    /// </summary>
    internal IReadOnlyList<int> Tokens { get; init; } = [];

    /// <summary>Mean log probability of the segment's tokens, or <see langword="null"/> when not available.</summary>
    public double? AverageLogProbability { get; init; }

    /// <summary>The model's probability that the window holds no speech, or <see langword="null"/> when not available.</summary>
    public double? NoSpeechProbability { get; init; }
}
