namespace Sharplight.Architectures;

/// <summary>
/// How <see cref="MiniCpmoChatTts"/> picks each step's codes (ChatTTS' <c>gen_logits</c> and <c>ConditionalChatTTS.generate</c>): every codebook's logits divided by
/// its temperature, then (not on the audio start step) the repetition penalty over the codebook's last 16 codes, top-p and top-k (each keeping at least 3), the end
/// code masked for the first 10 steps of every 25, and a draw (or the arg max when <see cref="Greedy"/>).
/// </summary>
internal sealed record MiniCpmoChatTtsSampling
{
    /// <summary>The temperatures of the four codebooks (MiniCPM-o's <c>_generate_mel_spec</c>: 0.1, 0.3, 0.1, 0.3).</summary>
    public IReadOnlyList<float> Temperatures { get; init; } = [0.1f, 0.3f, 0.1f, 0.3f];

    /// <summary>The top-p mass (the release's 0.7).</summary>
    public float TopP { get; init; } = 0.7f;

    /// <summary>The top-k count (the release's 20).</summary>
    public int TopK { get; init; } = 20;

    /// <summary>The repetition penalty (the release's 1: none).</summary>
    public float RepetitionPenalty { get; init; } = 1f;

    /// <summary>Takes the arg max of the processed logits instead of drawing.</summary>
    public bool Greedy { get; init; }

    /// <summary>The seed of the draws, or <see langword="null"/> for a random one.</summary>
    public int? Seed { get; init; }
}
