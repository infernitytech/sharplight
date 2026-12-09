namespace Sharplight.Llm.Serving;

/// <summary>Token accounting of one finished request.</summary>
/// <param name="PromptTokens">Length of the prompt.</param>
/// <param name="CompletionTokens">Generated tokens.</param>
/// <param name="CachedTokens">Prompt tokens served from the prefix cache instead of being computed (part of <paramref name="PromptTokens"/>).</param>
public readonly record struct GenerationUsage(int PromptTokens, int CompletionTokens, int CachedTokens)
{
    /// <summary>Prompt plus completion tokens.</summary>
    public int TotalTokens => PromptTokens + CompletionTokens;

    /// <summary>
    /// The part of <see cref="CompletionTokens"/> a chat choice spent inside its reasoning block, markers included (<c>&lt;think&gt;…&lt;/think&gt;</c>,
    /// Gemma 4 channel, harmony analysis). Counted by the chat layer (<see cref="Chat.ChatRun"/>) from the engine's per-chunk token counts
    /// (<see cref="GenerationChunk.TokenCount"/>); 0 for engine-level usage, plain completions and outputs without reasoning.
    /// </summary>
    public int ReasoningTokens { get; init; }
}
