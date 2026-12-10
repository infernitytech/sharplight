using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Extensions.AI;

/// <summary>
/// Phi-4-mini style (#2812): a JSON list of <c>{"name": "f", "arguments": {...}}</c> objects (or a single object) inside <c>&lt;|tool_call|&gt;</c> /
/// <c>&lt;|/tool_call|&gt;</c>, read like <see cref="ToolCallFormats.Phi4"/> on the serving path. One block can hold several calls
/// (<see cref="TryParseAll"/>). A <see cref="SharplightChatClient"/> uses it on its own when the chat template is Phi-4-mini's
/// (<see cref="ToolCallFormats.ForTemplate"/> returns <c>[Phi4]</c>) and <see cref="SharplightChatClientOptions.ToolCallParsers"/> is null.
/// </summary>
internal sealed class Phi4ToolCallParser : IToolCallParser
{
    /// <summary>Phi-4-mini's tool-call start marker.</summary>
    public string StartMarker => "<|tool_call|>";

    /// <summary>Phi-4-mini's tool-call end marker.</summary>
    public string EndMarker => "<|/tool_call|>";

    /// <summary>The call of a block that holds exactly one; null for none or several (use <see cref="TryParseAll"/>).</summary>
    public FunctionCallContent? TryParse(string body, ToolSchemas tools) => TryParseAll(body, tools) is [var only] ? only : null;

    /// <inheritdoc/>
    public IReadOnlyList<FunctionCallContent>? TryParseAll(string body, ToolSchemas tools)
    {
        ArgumentNullException.ThrowIfNull(body);
        ArgumentNullException.ThrowIfNull(tools);
        if (!ToolCallFormats.TryParseJsonCalls(body, out var parsed))
        {
            return null;
        }

        var calls = new List<FunctionCallContent>(parsed.Count);
        foreach (var call in parsed)
        {
            using var doc = JsonDocument.Parse(call.ArgumentsJson);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
            {
                return null; // arguments that are no object cannot become FunctionCallContent.Arguments: the block stays text
            }

            var args = new Dictionary<string, object?>();
            foreach (var p in doc.RootElement.EnumerateObject())
            {
                args[p.Name] = p.Value.Clone();
            }

            calls.Add(new FunctionCallContent(ToolCallIds.New(), call.Name, args));
        }

        return calls;
    }
}
