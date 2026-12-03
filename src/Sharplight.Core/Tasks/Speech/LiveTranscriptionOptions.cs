namespace Sharplight.Speech;

/// <summary>Settings of a live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>), part of <see cref="SpeechRecognitionOptions.Live"/>.</summary>
public sealed record LiveTranscriptionOptions
{
    /// <summary>
    /// How much new audio triggers the next update (1 s by default). Recognizers that re-decode the unconfirmed audio (every model without a native streaming form)
    /// run one pass per interval, so shorter intervals cost more compute; when a pass takes longer than the interval, the next one takes all audio received meanwhile.
    /// Streaming models (Kyutai STT, Nemotron ASR streaming) step their frames in chunks of this length (Nemotron: whole attention chunks, 320 ms at the default lookahead).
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

    /// <summary>Whether to yield <see cref="SpeechRecognitionUpdateKind.Partial"/> updates (on by default); off, only confirmed text is yielded.</summary>
    public bool PartialResults { get; init; } = true;

    /// <summary>The defaults.</summary>
    public static LiveTranscriptionOptions Default { get; } = new();
}
