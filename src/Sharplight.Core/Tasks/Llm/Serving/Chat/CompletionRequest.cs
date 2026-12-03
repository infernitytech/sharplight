using Sharplight.Llm.Structured;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>A plain text completion request (no chat template); the shared generation settings are on <see cref="GenerationRequestBase"/>.</summary>
public sealed record CompletionRequest : GenerationRequestBase
{
    /// <summary>Prompt text (tokenized with special tokens added); ignored when <see cref="PromptTokens"/> is not empty.</summary>
    public string? Prompt { get; init; }
    /// <summary>Already tokenized prompt; empty: tokenize <see cref="Prompt"/>.</summary>
    public ReadOnlyMemory<int> PromptTokens { get; init; }
    /// <summary>Maximum generated tokens; 0 uses <see cref="ModelServiceOptions.DefaultMaxTokens"/>.</summary>
    public int MaxTokens { get; init; }
    /// <summary>Number of independent completions.</summary>
    public int N { get; init; } = 1;
    /// <summary>Structure the completion must have, enforced with constrained decoding.</summary>
    public OutputFormat? ResponseFormat { get; init; }
}
