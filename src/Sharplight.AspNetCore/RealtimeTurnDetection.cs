namespace Sharplight.AspNetCore;

/// <summary>
/// Server-side turn detection of an OpenAI Realtime transcription session (<c>turn_detection</c> <c>server_vad</c>; <c>semantic_vad</c> is taken as <c>server_vad</c>):
/// a turn starts when the audio's level rises above <see cref="Threshold"/> and ends after <see cref="SilenceDuration"/> below it. With a voice activity detector
/// (<see cref="VoiceActivityFrameClassifier"/>, #1780) the detector's speech probability is compared with <see cref="Threshold"/> instead of the level.
/// </summary>
/// <param name="Type">The type the client gave (<c>server_vad</c> or <c>semantic_vad</c>), echoed back.</param>
/// <param name="Threshold">Activation threshold in [0, 1] (0.5 by default); higher needs louder audio, or with a detector a higher speech probability.</param>
/// <param name="PrefixPadding">Audio before the detected start that the turn includes (300 ms by default).</param>
/// <param name="SilenceDuration">Silence that ends a turn (500 ms by default).</param>
/// <param name="Model">
/// The voice activity model the client named (Sharplight's extension <c>turn_detection.model</c>, or the query's <c>vad_model</c>; #1786): a voice-activity model of the
/// host or an <see cref="Audio.IVoiceActivityDetector"/> registered under that key. <see langword="null"/> = the server's choice.
/// </param>
internal sealed record RealtimeTurnDetection(string Type, float Threshold, TimeSpan PrefixPadding, TimeSpan SilenceDuration, string? Model = null)
{
    /// <summary>OpenAI's defaults.</summary>
    public static RealtimeTurnDetection Default { get; } = new("server_vad", 0.5f, TimeSpan.FromMilliseconds(300), TimeSpan.FromMilliseconds(500));

    /// <summary>
    /// The RMS level (full scale = 1) a frame must reach to count as speech: <see cref="Threshold"/> maps linearly onto -60 dBFS (0) .. -20 dBFS (1), so the default
    /// 0.5 is -40 dBFS (speech at a normal distance is around -30 to -20, a quiet room below -50).
    /// </summary>
    public float Level => MathF.Pow(10f, (-60f + (40f * Threshold)) / 20f);
}
