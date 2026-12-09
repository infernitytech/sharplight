namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Thinking of a chat request (<see cref="ChatRequest.Reasoning"/>): on, off or as the chat template defaults it, the reasoning effort of models that steer by it, and an optional
/// reasoning token budget (<see cref="MaxTokens"/>). One option for what OpenAI calls <c>reasoning_effort</c>, chat templates
/// <c>enable_thinking</c> and Anthropic <c>thinking.budget_tokens</c>. Immutable.
/// </summary>
public sealed record ChatReasoning
{
    private ChatReasoning(bool? enabled, string? effort, int? maxTokens = null)
    {
        Enabled = enabled;
        Effort = effort;
        MaxTokens = maxTokens;
    }

    /// <summary>
    /// Whether the model thinks before it answers (the chat template's <c>enable_thinking</c>); null = as the template defaults it
    /// (<see cref="Default"/>: <c>enable_thinking</c> is not set, Qwen3 thinks, Gemma 4 does not).
    /// </summary>
    public bool? Enabled { get; }

    /// <summary>
    /// The reasoning effort (<c>low</c>, <c>medium</c>, <c>high</c>, ...) for models that steer by it (<see cref="GenerationRequest.ReasoningEffort"/>);
    /// <c>none</c> when thinking is off; null = the model's default effort.
    /// </summary>
    public string? Effort { get; }

    /// <summary>
    /// The reasoning token budget (#2642), or null for none. When the model has written this many tokens inside its reasoning block, the engine
    /// writes the template's end-of-reasoning marker (<c>&lt;/think&gt;</c>, Gemma 4's <c>&lt;channel|&gt;</c>) in its place, so the answer
    /// starts. With a budget, <see cref="ChatRequest.MaxTokens"/> counts the answer: the answer after the block ends with finish reason
    /// <see cref="FinishReason.Length"/> at that many tokens however much of the budget the reasoning used (#2668), so the whole output is at most the
    /// budget, the markers and the answer limit (unless <see cref="AnswerTakesUnusedBudget"/>). With <see cref="Default"/> the budget applies only when the template's default thinks (the
    /// prompt opens the reasoning block, or turning thinking on would not change the prompt — Qwen3); a template that does not think by default
    /// (Gemma 4) keeps thinking off and the request's limits as they are (#2652). Applies to templates with reasoning markers (<see cref="ReasoningMarkers"/>, also for models
    /// that steer by effort); Harmony models (gpt-oss) and templates without a reasoning block ignore it. Always null when thinking is off.
    /// </summary>
    public int? MaxTokens { get; }

    /// <summary>
    /// Whether reasoning that ends before the budget leaves the rest of it to the answer (Anthropic's <c>max_tokens</c>, which bounds thinking
    /// and answer together): the answer then may have <see cref="ChatRequest.MaxTokens"/> plus the unused budget. False by default: the answer
    /// limit is the answer's own (#2668). Has no effect without <see cref="MaxTokens"/>.
    /// </summary>
    public bool AnswerTakesUnusedBudget { get; init; }

    /// <summary>Thinking on, at the model's default effort.</summary>
    public static ChatReasoning On { get; } = new(true, null);

    /// <summary>
    /// Thinking as the chat template defaults it (#2652): <c>enable_thinking</c> is not set and the model's default effort applies, as without
    /// a reasoning option. What it adds is a budget that keeps that default: <c>Default.WithMaxTokens(n)</c> caps the reasoning of a model that
    /// thinks by default without turning thinking on for one that does not (see <see cref="MaxTokens"/>).
    /// </summary>
    public static ChatReasoning Default { get; } = new(null, null);

    /// <summary>Thinking off (effort <c>none</c>).</summary>
    public static ChatReasoning Off { get; } = new(false, ReasoningEffortSteering.None);

    /// <summary>Thinking at <paramref name="effort"/>; <c>none</c> is <see cref="Off"/>.</summary>
    /// <exception cref="ArgumentException"><paramref name="effort"/> is null or empty.</exception>
    public static ChatReasoning WithEffort(string effort)
    {
        ArgumentException.ThrowIfNullOrEmpty(effort);
        return string.Equals(effort, ReasoningEffortSteering.None, StringComparison.OrdinalIgnoreCase) ? Off : new ChatReasoning(true, effort);
    }

    /// <summary>This reasoning with a token budget (<see cref="MaxTokens"/>); null removes it. Thinking off stays off without a budget.</summary>
    /// <param name="maxTokens">Reasoning tokens before the end marker is forced (0 closes the block at once), or null.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxTokens"/> is negative.</exception>
    public ChatReasoning WithMaxTokens(int? maxTokens)
    {
        if (maxTokens is int n)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(n, nameof(maxTokens));
        }

        return Enabled != false ? new ChatReasoning(Enabled, Effort, maxTokens) { AnswerTakesUnusedBudget = AnswerTakesUnusedBudget } : this;
    }
}
