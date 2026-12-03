namespace Sharplight.Speech;

/// <summary>
/// Temperature fallback of prompted speech decoders (Whisper; <see cref="SpeechRecognitionOptions.TemperatureFallback"/>): a window whose text is
/// too repetitive (gzip compression ratio above <see cref="CompressionRatioThreshold"/>) or too unlikely (mean token log probability below
/// <see cref="LogProbabilityThreshold"/>) is decoded again by sampling at the next of <see cref="Temperatures"/>, keeping the most likely of
/// <see cref="Candidates"/> samples, until a result passes or the temperatures run out (the last result is kept). Windows that are probably
/// silent (no-speech probability above 0.6 and a log probability below the threshold) are not retried. These are the rules and defaults of the
/// original Whisper and whisper.cpp.
/// </summary>
public sealed record TemperatureFallbackOptions
{
    /// <summary>The sampling temperatures of the retries, in order (the first attempt uses <see cref="SpeechRecognitionOptions.Sampling"/> or beam search).</summary>
    public IReadOnlyList<float> Temperatures { get; init; } = [0.2f, 0.4f, 0.6f, 0.8f, 1.0f];

    /// <summary>A text whose UTF-8 bytes compress (zlib) by more than this factor counts as repetitive; <see langword="null"/>: not checked.</summary>
    public double? CompressionRatioThreshold { get; init; } = 2.4;

    /// <summary>A text whose mean token log probability is below this counts as failed; <see langword="null"/>: not checked.</summary>
    public double? LogProbabilityThreshold { get; init; } = -1.0;

    /// <summary>Samples per retry; the one with the highest mean token log probability is kept (the reference's <c>best_of</c>).</summary>
    public int Candidates { get; init; } = 5;

    /// <summary>The settings of the original Whisper and whisper.cpp, which are also the defaults of a new instance (temperatures 0.2 to 1.0, compression ratio 2.4, log probability -1, best of 5).</summary>
    public static TemperatureFallbackOptions Whisper { get; } = new();
}
