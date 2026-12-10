using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Extensions.AI;

/// <summary>
/// The tool-call format of a <see cref="SharplightChatClient"/> request for the shared <see cref="ChatOutputParser"/>: blocks between the
/// first parser's <see cref="IToolCallParser.StartMarker"/> and <see cref="IToolCallParser.EndMarker"/>, read by every parser with those
/// same markers, in order (the parsers coerce arguments to the request's tool schemas).
/// </summary>
internal sealed class ToolCallParserFormat : IToolCallFormat
{
    private readonly IReadOnlyList<IToolCallParser> _parsers;
    private readonly ToolSchemas _tools;

    /// <exception cref="ArgumentException"><paramref name="parsers"/> is empty, or the first parser has an empty marker.</exception>
    public ToolCallParserFormat(IEnumerable<IToolCallParser> parsers, ToolSchemas tools)
    {
        ArgumentNullException.ThrowIfNull(parsers);
        var list = parsers.ToList();
        if (list.Count == 0)
        {
            throw new ArgumentException("At least one tool-call parser is needed.", nameof(parsers));
        }

        var first = list[0];
        if (string.IsNullOrEmpty(first.StartMarker) || string.IsNullOrEmpty(first.EndMarker))
        {
            throw new ArgumentException($"The tool-call parser {first.GetType().Name} has an empty start or end marker.", nameof(parsers));
        }

        StartMarker = first.StartMarker;
        EndMarker = first.EndMarker;
        _parsers = [.. list.Where(p => p.StartMarker == first.StartMarker && p.EndMarker == first.EndMarker)];
        _tools = tools;
    }

    public string Name => "sharplight-chat-client";

    public string? StartMarker { get; }

    public string? EndMarker { get; }

    public bool AllowLeadingJson => false;

    public bool TryParse(string block, out IReadOnlyList<ParsedCall> calls)
    {
        foreach (var parser in _parsers)
        {
            if (parser.TryParseAll(block, _tools) is { Count: > 0 } parsed)
            {
                var typeInfo = AIJsonUtilities.DefaultOptions.GetTypeInfo(typeof(IDictionary<string, object?>));
                calls = [.. parsed.Select(call => new ParsedCall(call.Name,
                    JsonSerializer.Serialize(call.Arguments ?? new Dictionary<string, object?>(), typeInfo)))];
                return true;
            }
        }

        calls = [];
        return false;
    }
}
