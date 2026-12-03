using Microsoft.Extensions.AI;

namespace Sharplight.Extensions.AI.Tests;

/// <summary>A caller's own tool-call parser: Hermes-style JSON inside <c>&lt;call&gt;</c> / <c>&lt;/call&gt;</c>.</summary>
internal sealed class CallTagParser : IToolCallParser
{
    private readonly JsonToolCallParser _json = new();

    public string StartMarker => "<call>";

    public string EndMarker => "</call>";

    public FunctionCallContent? TryParse(string body, ToolSchemas tools) => _json.TryParse(body, tools);
}
