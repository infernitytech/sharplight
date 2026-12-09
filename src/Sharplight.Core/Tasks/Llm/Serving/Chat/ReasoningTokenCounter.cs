namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Counts the generated tokens of one chat choice that went into its reasoning block (<see cref="GenerationUsage.ReasoningTokens"/>), from the
/// engine's per-chunk token counts (<see cref="GenerationChunk.TokenCount"/>). An engine that reports no counts falls back to one token per
/// chunk with text, which is exact for engines that stream one chunk per token and an estimate otherwise.
/// </summary>
internal sealed class ReasoningTokenCounter
{
    private int _reported;
    private int _reasoning;
    private int _reasoningTextChunks;

    /// <summary>Accounts one chunk.</summary>
    /// <param name="chunk">The streamed chunk.</param>
    /// <param name="inReasoning">Whether the chunk's tokens belong to the reasoning block.</param>
    public void Add(GenerationChunk chunk, bool inReasoning)
    {
        _reported += chunk.TokenCount;
        if (inReasoning)
        {
            _reasoning += chunk.TokenCount;
        }

        if (inReasoning && chunk.Text.Length > 0)
        {
            _reasoningTextChunks++;
        }
    }

    /// <summary>The reasoning tokens of the choice, at most <paramref name="completionTokens"/>.</summary>
    /// <param name="completionTokens">The choice's generated tokens.</param>
    /// <returns>The count.</returns>
    public int Total(int completionTokens)
    {
        int count = _reported > 0 ? _reasoning : _reasoningTextChunks;
        return Math.Clamp(count, 0, Math.Max(0, completionTokens));
    }
}
