namespace Sharplight.Speech;

/// <summary>What a <see cref="SpeechRecognitionUpdate"/> of <see cref="ISpeechRecognizer.TranscribeLiveAsync"/> carries.</summary>
public enum SpeechRecognitionUpdateKind
{
    /// <summary>
    /// The text recognized after the last final update so far, which may still change: it replaces the previous partial update (an empty text clears it).
    /// </summary>
    Partial,

    /// <summary>
    /// Newly confirmed text, which never changes again: it follows the previous final update's text and clears the partial text (with partial results on, a partial
    /// update with the rest follows).
    /// </summary>
    Final,
}
