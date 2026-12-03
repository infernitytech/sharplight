namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Whether and which tools the model should use (OpenAI <c>tool_choice</c>): <see cref="Auto"/>, <see cref="None"/>, <see cref="Required"/> or
/// one named function (<see cref="Function(string)"/>). Immutable.
/// </summary>
public sealed record ToolChoice
{
    private ToolChoice(ToolChoiceMode mode, string? functionName)
    {
        Mode = mode;
        FunctionName = functionName;
    }

    /// <summary>The kind of choice.</summary>
    public ToolChoiceMode Mode { get; }

    /// <summary>The function the model must call with <see cref="ToolChoiceMode.Function"/>; null otherwise.</summary>
    public string? FunctionName { get; }

    /// <summary>The model decides whether to call a tool.</summary>
    public static ToolChoice Auto { get; } = new(ToolChoiceMode.Auto, null);

    /// <summary>Tools are not offered.</summary>
    public static ToolChoice None { get; } = new(ToolChoiceMode.None, null);

    /// <summary>The model should call some tool.</summary>
    public static ToolChoice Required { get; } = new(ToolChoiceMode.Required, null);

    /// <summary>Only the function <paramref name="name"/> is offered, and the model must call it.</summary>
    /// <exception cref="ArgumentException"><paramref name="name"/> is null or empty.</exception>
    public static ToolChoice Function(string name)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        return new ToolChoice(ToolChoiceMode.Function, name);
    }
}
