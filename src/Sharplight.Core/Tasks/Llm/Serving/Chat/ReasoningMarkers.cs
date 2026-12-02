namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// The markers around a chat model's reasoning (thinking) block, detected from the chat template like <see cref="ToolCallFormats.ForTemplate"/>
/// detects tool-call formats: <c>&lt;think&gt;…&lt;/think&gt;</c> (Qwen3, DeepSeek-R1 and most others) or Gemma 4's thought channel
/// <c>&lt;|channel&gt;thought\n…&lt;channel|&gt;</c> (#693). Harmony templates (gpt-oss) are handled by
/// <see cref="ChatOutputParserOptions.Harmony"/> instead.
/// </summary>
/// <param name="Start">Text that opens a reasoning block (for Gemma 4 including the channel name <c>thought</c>; the line break after it is
/// leading whitespace, which the parser drops).</param>
/// <param name="End">Text that closes a reasoning block.</param>
/// <param name="ControlTokens">The control tokens the markers are written with (grammar constraints let the model produce them by text).</param>
public sealed record ReasoningMarkers(string Start, string End, IReadOnlyList<string> ControlTokens)
{
    /// <summary>
    /// A tool call's start marker also ends the reasoning block while tools are offered: the model may start a call before it closes
    /// the block (Gemma 4, #703; <see cref="ChatOutputParserOptions.ToolCallsEndReasoning"/>).
    /// </summary>
    public bool EndsAtToolCall { get; init; }

    /// <summary><c>&lt;think&gt;</c> / <c>&lt;/think&gt;</c>, the default.</summary>
    public static ReasoningMarkers Think { get; } = new(ChatOutputParserOptions.DefaultReasoningStart, ChatOutputParserOptions.DefaultReasoningEnd,
        [ChatOutputParserOptions.DefaultReasoningStart, ChatOutputParserOptions.DefaultReasoningEnd]);

    /// <summary>Gemma 4's thought channel: <c>&lt;|channel&gt;thought</c> … <c>&lt;channel|&gt;</c>.</summary>
    public static ReasoningMarkers Gemma4Channel { get; } = new("<|channel>thought", "<channel|>", ["<|channel>", "<channel|>"])
    {
        EndsAtToolCall = true,
    };

    /// <summary>The known marker pairs, in detection order.</summary>
    public static IReadOnlyList<ReasoningMarkers> Known { get; } = [Gemma4Channel, Think];

    /// <summary>The known markers whose start marker the chat template writes, or null when it writes none (no reasoning template).</summary>
    /// <param name="template">The chat template source, or null.</param>
    /// <returns>The template's reasoning markers, or null.</returns>
    public static ReasoningMarkers? Find(string? template)
        => string.IsNullOrEmpty(template) ? null : Known.FirstOrDefault(m => template.Contains(m.Start, StringComparison.Ordinal));

    /// <summary>The template's reasoning markers (<see cref="Find"/>), else <see cref="Think"/>.</summary>
    /// <param name="template">The chat template source, or null.</param>
    /// <returns>The markers the output parser should split reasoning by.</returns>
    public static ReasoningMarkers ForTemplate(string? template) => Find(template) ?? Think;
}
