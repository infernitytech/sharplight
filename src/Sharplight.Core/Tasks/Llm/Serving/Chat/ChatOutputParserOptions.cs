namespace Sharplight.Llm.Serving.Chat;

/// <summary>Configuration of a <see cref="ChatOutputParser"/>: reasoning markers, tool-call formats and stop strings.</summary>
internal sealed record ChatOutputParserOptions
{
    /// <summary>The default marker that opens a reasoning block.</summary>
    public const string DefaultReasoningStart = "<think>";

    /// <summary>The default marker that closes a reasoning block.</summary>
    public const string DefaultReasoningEnd = "</think>";

    /// <summary>Tool-call formats to recognise; empty disables tool-call parsing.</summary>
    public IReadOnlyList<IToolCallFormat> ToolCallFormats { get; init; } = [];

    /// <summary>
    /// Names of the offered tools. Empty disables tool-call parsing. A call inside a format's own markers is a call also when it names another tool (#2563: the caller
    /// answers it as unknown, instead of the model's call markup ending up in the answer); a bare JSON object (<see cref="IToolCallFormat.AllowLeadingJson"/>) is a call
    /// only when it names an offered tool, otherwise it is the answer.
    /// </summary>
    public IReadOnlyCollection<string> ToolNames { get; init; } = [];

    /// <summary>
    /// The prompt already opened a reasoning block, so the output starts with reasoning. Compute it with
    /// <see cref="ChatOutputParser.PromptEndsInReasoning"/>.
    /// </summary>
    public bool StartsInReasoning { get; init; }

    /// <summary>
    /// The output continues text of the prompt (#2281, <see cref="ChatRequest.ContinueFinalMessage"/>): the leading whitespace of the first block,
    /// when it is the answer, stays (an answer cut after "is" continues with " Paris").
    /// </summary>
    public bool ContinuesText { get; init; }

    /// <summary>Marker that opens a reasoning block.</summary>
    public string ReasoningStart { get; init; } = DefaultReasoningStart;

    /// <summary>Marker that closes a reasoning block.</summary>
    public string ReasoningEnd { get; init; } = DefaultReasoningEnd;

    /// <summary>
    /// While tools are offered, a tool-call start marker of <see cref="ToolCallFormats"/> also ends a reasoning block, and the call is parsed
    /// (Gemma 4 may start a call inside its thought channel, #703). Take it from <see cref="ReasoningMarkers.EndsAtToolCall"/>.
    /// </summary>
    public bool ToolCallsEndReasoning { get; init; }

    /// <summary>
    /// The output is OpenAI harmony (gpt-oss): analysis messages are reasoning, messages to <c>functions.*</c> are tool calls and
    /// the final message is content. Detect it with <see cref="ChatOutputParser.IsHarmonyTemplate"/>.
    /// </summary>
    public bool Harmony { get; init; }

    /// <summary>
    /// The answer is JSON that may come inside a Markdown code fence (<c>```json\n</c> or <c>```\n</c> before it, <c>```</c> at the end of
    /// the output), as the chat grammar of a JSON response format allows (#753): the fence and the whitespace before its closing backticks
    /// are dropped from the content, so the content is the JSON value. An answer without a fence is returned as is.
    /// </summary>
    public bool StripJsonFence { get; init; }

    /// <summary>
    /// The output ends before the first occurrence of any of these (for generators that do not stop on strings themselves).
    /// Empty when the generator already handles stop strings.
    /// </summary>
    public IReadOnlyList<string> StopStrings { get; init; } = [];
}
