using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Extensions.AI;

/// <summary>
/// Gemma 4 style (#733): <c>call:NAME{key:value,...}</c> inside <c>&lt;|tool_call&gt;</c> / <c>&lt;tool_call|&gt;</c>, arguments in Gemma 4's
/// value notation (<see cref="Gemma4Values"/>: <c>&lt;|"|&gt;</c>-delimited strings, bare keys). A <see cref="SharplightChatClient"/> uses it on
/// its own when the chat template is Gemma 4's and <see cref="SharplightChatClientOptions.ToolCallStart"/> / <see cref="SharplightChatClientOptions.ToolCallEnd"/>
/// keep their defaults. Top-level values of parameters declared <c>string</c> stay strings (a bare <c>3</c> becomes <c>"3"</c>).
/// </summary>
public sealed class Gemma4ToolCallParser : IToolCallParser
{
    /// <summary>Gemma 4's tool-call start marker.</summary>
    public const string StartMarker = "<|tool_call>";
    /// <summary>Gemma 4's tool-call end marker.</summary>
    public const string EndMarker = "<tool_call|>";

    /// <inheritdoc/>
    public FunctionCallContent? TryParse(string body, ToolSchemas tools)
    {
        ArgumentNullException.ThrowIfNull(body);
        ArgumentNullException.ThrowIfNull(tools);
        if (!Gemma4Values.TryParseCall(body, out var call))
        {
            return null;
        }

        using var doc = JsonDocument.Parse(call.ArgumentsJson);
        var args = new Dictionary<string, object?>();
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            var v = p.Value;
            args[p.Name] = tools.ParameterType(call.Name, p.Name) == "string" && v.ValueKind != JsonValueKind.String
                ? v.ValueKind == JsonValueKind.Null ? null : v.GetRawText()
                : v.ValueKind == JsonValueKind.String ? v.GetString() : v.Clone();
        }

        return new FunctionCallContent(ToolCallIds.New(), call.Name, args);
    }
}
