using Microsoft.Extensions.AI;

namespace Sharplight.Extensions.AI;

/// <summary>
/// Turns one tool-call block of the model output into a <see cref="FunctionCallContent"/>. The parser names the markers around the
/// blocks it reads (<see cref="StartMarker"/>, <see cref="EndMarker"/>); see <see cref="SharplightChatClientOptions.ToolCallParsers"/>.
/// </summary>
public interface IToolCallParser
{
    /// <summary>The text that opens a tool-call block this parser reads (the model's tool-call tag, e.g. <c>&lt;tool_call&gt;</c>).</summary>
    public string StartMarker { get; }

    /// <summary>The text that closes a tool-call block this parser reads (e.g. <c>&lt;/tool_call&gt;</c>).</summary>
    public string EndMarker { get; }

    /// <summary>Parses the text between the tool-call start and end markers.</summary>
    /// <param name="body">Raw text between <see cref="StartMarker"/> and <see cref="EndMarker"/>.</param>
    /// <param name="tools">The tools offered in the request, for coercing argument types.</param>
    /// <returns>The call, or null if <paramref name="body"/> is not in this parser's format (the next parser is then tried).</returns>
    public FunctionCallContent? TryParse(string body, ToolSchemas tools);
}
