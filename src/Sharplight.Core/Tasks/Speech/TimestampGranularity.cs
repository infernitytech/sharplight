namespace Sharplight.Speech;

/// <summary>How fine the timestamps of a transcription are.</summary>
public enum TimestampGranularity
{
    /// <summary>
    /// No timestamps in the result: each window of audio becomes one segment, whose times are the window bounds. A recording of one window
    /// is decoded without timestamp tokens (the default decoding of Hugging Face transformers; slightly faster). Longer recordings are decoded
    /// with them internally, as with <see cref="Segment"/>, so windows advance to their last complete segment and the text equals Segment's (#942).
    /// </summary>
    None = -1,

    /// <summary>Segment start and end times only.</summary>
    Segment,

    /// <summary>Segment times plus per-word times (<see cref="TranscriptionSegment.Words"/>), where the model supports it.</summary>
    Word,
}
