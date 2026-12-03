using Sharplight.Audio;
using Sharplight.Llm;

namespace Sharplight.Speech;

/// <summary>Per-request settings of <see cref="ISpeechRecognizer"/>; implementations ignore what their model cannot do.</summary>
public sealed record SpeechRecognitionOptions
{
    /// <summary>Spoken language (ISO 639-1, e.g. <c>en</c>), or <see langword="null"/> to detect it.</summary>
    public string? Language { get; init; }

    /// <summary>Translate the speech into English instead of transcribing it (multilingual Whisper-style models).</summary>
    public bool Translate { get; init; }

    /// <summary>Timestamp detail of the result.</summary>
    public TimestampGranularity Timestamps { get; init; } = TimestampGranularity.Segment;

    /// <summary>Text that conditions the decoder (vocabulary, spelling, style), or <see langword="null"/>.</summary>
    public string? Prompt { get; init; }

    /// <summary>
    /// Long recordings: prompt each window with the text of the previous ones (more consistent spelling and style, but a misrecognized window
    /// can derail the next ones). Off by default, as in Hugging Face transformers; the original Whisper and whisper.cpp turn it on.
    /// </summary>
    public bool ConditionOnPreviousText { get; init; }

    /// <summary>Token selection of the text decoder; greedy by default, as recognizers are evaluated. Ignored with beam search.</summary>
    public SamplingOptions Sampling { get; init; } = SamplingOptions.Greedy;

    /// <summary>
    /// Beams of a beam search over the text tokens (scores normalized by length, as in Hugging Face transformers' <c>num_beams</c>); 1 (the
    /// default) decodes with <see cref="Sampling"/>. More beams cost one decoder pass per beam and token.
    /// </summary>
    public int BeamSize { get; init; } = 1;

    /// <summary>
    /// Decode windows whose text looks failed (repetitive or unlikely) again at rising sampling temperatures (prompted decoders with timestamp
    /// tokens: Whisper), or <see langword="null"/> (the default, as in Hugging Face transformers) to keep the first result. The original Whisper and
    /// whisper.cpp use <see cref="TemperatureFallbackOptions.Whisper"/>. Retries are seeded from <see cref="SamplingOptions.Seed"/> of <see cref="Sampling"/>
    /// when it has one. A retry above temperature 0.5 drops the previous text from the next window's prompt.
    /// </summary>
    public TemperatureFallbackOptions? TemperatureFallback { get; init; }

    /// <summary>
    /// Long recordings: find the stretches of speech first with a voice activity detector and transcribe only those, grouped into windows of at most 30 seconds that
    /// start at speech (no fixed 30 s grid over silence; fewer hallucinated words in pauses, less encoder work), with these settings of the detector; segment times
    /// stay relative to the whole recording. <see langword="null"/> (the default) transcribes the whole recording. The detector is the one attached with
    /// <see cref="SpeechRecognizerExtensions.WithVoiceActivityDetector"/>, else the <see cref="IVoiceActivityDetector"/> of the recognizer's container
    /// (<c>services.AddTaskClient&lt;IVoiceActivityDetector&gt;(...)</c>); without one the request fails.
    /// </summary>
    public VoiceActivityDetectionOptions? VoiceActivity { get; init; }

    /// <summary>Settings of a live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>), or <see langword="null"/> for the defaults; other calls ignore them.</summary>
    public LiveTranscriptionOptions? Live { get; init; }
}
