namespace Sharplight.Studio.Services.CodingTools;

/// <summary>
/// A command-line coding agent whose model API Studio can point at its own server: which file holds its settings, how that file is
/// edited and which keys a connection sets.
/// </summary>
internal abstract class CodingTool
{
    /// <summary>Stable id (stored in the state file).</summary>
    public abstract string Id { get; }

    /// <summary>Display name.</summary>
    public abstract string Title { get; }

    /// <summary>The executable looked up on <c>PATH</c> to tell whether the tool is installed.</summary>
    public abstract string Command { get; }

    /// <summary>The tool talks the Anthropic Messages API (else the OpenAI chat completions API).</summary>
    public abstract bool UsesAnthropicApi { get; }

    /// <summary>The settings file the connection edits.</summary>
    /// <param name="home">The user's home folder.</param>
    /// <param name="variable">Reads an environment variable.</param>
    public abstract string ConfigPath(string home, Func<string, string?> variable);

    /// <summary>Opens the settings file's text (null when it does not exist).</summary>
    public abstract IConfigDocument Open(string? text, string path);

    /// <summary>The keys a connection to <paramref name="endpoint"/> sets, in order, with their raw values (null removes the key).</summary>
    public abstract IReadOnlyList<KeyValuePair<string, string?>> Values(CodingToolEndpoint endpoint);

    /// <summary>A token for tools that need one even when the server requires no key.</summary>
    protected static string Token(CodingToolEndpoint endpoint) => endpoint.ApiKey.Length > 0 ? endpoint.ApiKey : "sharplight";
}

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
        return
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
    }
}

/// <summary>OpenAI Codex CLI: a model provider in <c>~/.codex/config.toml</c> (or <c>$CODEX_HOME</c>).</summary>
internal sealed class CodexTool : CodingTool
{
    /// <summary>The provider id written into the file.</summary>
    public const string ProviderId = "sharplight-studio";

    /// <inheritdoc/>
    public override string Id => "codex";

    /// <inheritdoc/>
    public override string Title => "Codex CLI";

    /// <inheritdoc/>
    public override string Command => "codex";

    /// <inheritdoc/>
    public override bool UsesAnthropicApi => false;

    /// <inheritdoc/>
    public override string ConfigPath(string home, Func<string, string?> variable)
        => Path.Combine(variable("CODEX_HOME") is { Length: > 0 } dir ? dir : Path.Combine(home, ".codex"), "config.toml");

    /// <inheritdoc/>
    public override IConfigDocument Open(string? text, string path) => TomlConfigDocument.Parse(text);

    /// <inheritdoc/>
    public override IReadOnlyList<KeyValuePair<string, string?>> Values(CodingToolEndpoint endpoint)
    {
        var provider = new List<string>
        {
            "name = \"Sharplight Studio\"",
            $"base_url = {TomlConfigDocument.String(endpoint.BaseUrl + "/v1")}",
            // Studio's server answers chat completions, not the Responses API.
            "wire_api = \"chat\"",
        };
        if (endpoint.ApiKey.Length > 0)
        {
            provider.Add($"http_headers = {{ \"Authorization\" = {TomlConfigDocument.String("Bearer " + endpoint.ApiKey)} }}");
        }

        return
        [
            new("model", TomlConfigDocument.String(endpoint.Model)),
            new("model_provider", TomlConfigDocument.String(ProviderId)),
            new($"[model_providers.{ProviderId}]", string.Join("\n", provider)),
        ];
    }
}

/// <summary>OpenCode: an OpenAI-compatible provider in <c>~/.config/opencode/opencode.json</c> (or <c>$XDG_CONFIG_HOME</c>).</summary>
internal sealed class OpenCodeTool : CodingTool
{
    /// <summary>The provider id written into the file.</summary>
    public const string ProviderId = "sharplight-studio";

    /// <inheritdoc/>
    public override string Id => "opencode";

    /// <inheritdoc/>
    public override string Title => "OpenCode";

    /// <inheritdoc/>
    public override string Command => "opencode";

    /// <inheritdoc/>
    public override bool UsesAnthropicApi => false;

    /// <inheritdoc/>
    public override string ConfigPath(string home, Func<string, string?> variable)
        => Path.Combine(variable("XDG_CONFIG_HOME") is { Length: > 0 } dir ? dir : Path.Combine(home, ".config"), "opencode", "opencode.json");

    /// <inheritdoc/>
    public override IConfigDocument Open(string? text, string path) => JsonConfigDocument.Parse(text, path);

    /// <inheritdoc/>
    public override IReadOnlyList<KeyValuePair<string, string?>> Values(CodingToolEndpoint endpoint)
    {
        var model = JsonConfigDocument.String(endpoint.Model);
        var provider = "{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"Sharplight Studio\",\"options\":{\"baseURL\":"
            + JsonConfigDocument.String(endpoint.BaseUrl + "/v1") + ",\"apiKey\":" + JsonConfigDocument.String(Token(endpoint))
            + "},\"models\":{" + model + ":{\"name\":" + model + "}}}";
        return
        [
            new("model", JsonConfigDocument.String(ProviderId + "/" + endpoint.Model)),
            new("provider/" + ProviderId, JsonConfigDocument.Raw(System.Text.Json.Nodes.JsonNode.Parse(provider))),
        ];
    }
}
