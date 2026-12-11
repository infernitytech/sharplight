namespace Sharplight.Speech;

/// <summary>Settings of a live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>), part of <see cref="SpeechRecognitionOptions.Live"/>.</summary>
public sealed record LiveTranscriptionOptions
{
    /// <summary>
    /// How much new audio triggers the next update (1 s by default). Recognizers that re-decode the unconfirmed audio (every model without a native streaming form)
    /// run one pass per interval, so shorter intervals cost more compute; when a pass takes longer than the interval, the next one takes all audio received meanwhile.
    /// Streaming models (Kyutai STT, Nemotron ASR streaming) step their frames in chunks of this length (Nemotron: whole attention chunks of the trained lookahead
    /// nearest it: 1 s gives its most accurate 1.12 s chunks, which keep the last word and period of recordings that end right after the speech, 320 ms the
    /// 320 ms chunks, #2252).
    /// Models trained for buffered streaming (Parakeet Unified) take the trained chunk closest to it, with a right context (lookahead) of the same length: 1 s gives
    /// their most accurate 1.04 s chunks, 160 ms the 160 ms chunks; every chunk encodes a window of up to 5.6 s of left context, so shorter chunks cost more compute.
    /// </summary>
    public TimeSpan UpdateInterval { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>
    /// Re-decoding recognizers: the longest stretch of unconfirmed audio decoded at once (24 s by default, below Whisper's 30 s window). When the audio since the last
    /// confirmed segment grows beyond it, everything but its last segment is confirmed as it stands.
    /// </summary>
    public TimeSpan MaxPendingAudio { get; init; } = TimeSpan.FromSeconds(24);

    /// <summary>
    /// Re-decoding recognizers: how many consecutive passes must agree on a word before it is confirmed (2 by default, the "local agreement" of whisper_streaming;
    /// 1 confirms every word of every pass at once). Higher values give fewer corrections and more latency.
    /// </summary>
    public int AgreementPasses { get; init; } = 2;

    /// <summary>
    /// Recognizers with a spoken-language identifier attached (<see cref="SpeechRecognizerExtensions.WithLanguageIdentifier"/>) that need a language, in a request
    /// without one: how much speech, counted from its onset (the first 20 ms above -40 dBFS), the identifier hears before the transcription starts in the identified
    /// language (1 s by default; the language then holds for the whole stream). Shorter windows give the first word sooner and a less certain language; the
    /// held-back audio is transcribed right after, so nothing is lost. Ignored when the request names a language or the recognizer detects it itself.
    /// </summary>
    public TimeSpan LanguageIdentificationWindow { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>Whether to yield <see cref="SpeechRecognitionUpdateKind.Partial"/> updates (on by default); off, only confirmed text is yielded.</summary>
    public bool PartialResults { get; init; } = true;
}
