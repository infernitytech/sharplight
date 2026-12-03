namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Thinking of a chat request (<see cref="ChatRequest.Reasoning"/>): on or off, and the reasoning effort of models that steer by it. One option
/// for what OpenAI calls <c>reasoning_effort</c> and chat templates <c>enable_thinking</c>. Immutable.
/// </summary>
public sealed record ChatReasoning
{
    private ChatReasoning(bool enabled, string? effort)
    {
        Enabled = enabled;
        Effort = effort;
    }

    /// <summary>Whether the model thinks before it answers (the chat template's <c>enable_thinking</c>).</summary>
    public bool Enabled { get; }

    /// <summary>
    /// The reasoning effort (<c>low</c>, <c>medium</c>, <c>high</c>, ...) for models that steer by it (<see cref="GenerationRequest.ReasoningEffort"/>);
    /// <c>none</c> when thinking is off; null = the model's default effort.
    /// </summary>
    public string? Effort { get; }

    /// <summary>Thinking on, at the model's default effort.</summary>
    public static ChatReasoning On { get; } = new(true, null);

    /// <summary>Thinking off (effort <c>none</c>).</summary>
    public static ChatReasoning Off { get; } = new(false, ReasoningEffortSteering.None);

    /// <summary>Thinking at <paramref name="effort"/>; <c>none</c> is <see cref="Off"/>.</summary>
    /// <exception cref="ArgumentException"><paramref name="effort"/> is null or empty.</exception>
    public static ChatReasoning WithEffort(string effort)
    {
        ArgumentException.ThrowIfNullOrEmpty(effort);
        return string.Equals(effort, ReasoningEffortSteering.None, StringComparison.OrdinalIgnoreCase) ? Off : new ChatReasoning(true, effort);
    }
}
