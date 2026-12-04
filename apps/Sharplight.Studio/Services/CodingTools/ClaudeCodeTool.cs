namespace Sharplight.Studio.Services.CodingTools;

/// <summary>Claude Code: environment variables in <c>~/.claude/settings.json</c> (or <c>$CLAUDE_CONFIG_DIR</c>).</summary>
internal sealed class ClaudeCodeTool : CodingTool
{
    /// <inheritdoc/>
    public override string Id => "claude-code";

    /// <inheritdoc/>
    public override string Title => "Claude Code";

    /// <inheritdoc/>
    public override string Command => "claude";

    /// <inheritdoc/>
    public override bool UsesAnthropicApi => true;

    /// <inheritdoc/>
    public override string ConfigPath(string home, Func<string, string?> variable)
        => Path.Combine(variable("CLAUDE_CONFIG_DIR") is { Length: > 0 } dir ? dir : Path.Combine(home, ".claude"), "settings.json");

    /// <inheritdoc/>
    public override IConfigDocument Open(string? text, string path) => JsonConfigDocument.Parse(text, path);

    /// <inheritdoc/>
    public override IReadOnlyList<KeyValuePair<string, string?>> Values(CodingToolEndpoint endpoint)
    {
        var model = JsonConfigDocument.String(endpoint.Model);
        List<KeyValuePair<string, string?>> values =
        [
            new("env/ANTHROPIC_BASE_URL", JsonConfigDocument.String(endpoint.BaseUrl)),
            new("env/ANTHROPIC_AUTH_TOKEN", JsonConfigDocument.String(Token(endpoint))),
            // An API key in the settings would be sent as well; it is put back on reset.
            new("env/ANTHROPIC_API_KEY", null),
            new("env/ANTHROPIC_MODEL", model),
            new("env/ANTHROPIC_DEFAULT_OPUS_MODEL", model),
            new("env/ANTHROPIC_DEFAULT_SONNET_MODEL", model),
            new("env/ANTHROPIC_DEFAULT_HAIKU_MODEL", model),
            new("env/ANTHROPIC_SMALL_FAST_MODEL", model),
            new("env/CLAUDE_CODE_SUBAGENT_MODEL", model),
        ];
        if (endpoint.ContextLength > 0)
        {
            // Claude Code takes a model it does not know for a 1M-token one and would never compact before the server's limit.
            values.Add(new("env/CLAUDE_CODE_MAX_CONTEXT_TOKENS", JsonConfigDocument.String(Invariant(endpoint.ContextLength))));
            values.Add(new("env/CLAUDE_CODE_MAX_OUTPUT_TOKENS", JsonConfigDocument.String(Invariant(endpoint.MaxOutputTokens))));
        }

        return values;
    }
}
