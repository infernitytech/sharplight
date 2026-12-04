namespace Sharplight.Studio.Services.CodingTools;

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
            // Codex's preferred wire API (its chat completions one is deprecated); Studio's server answers /v1/responses (#1007).
            "wire_api = \"responses\"",
        };
        if (endpoint.ApiKey.Length > 0)
        {
            provider.Add($"http_headers = {{ \"Authorization\" = {TomlConfigDocument.String("Bearer " + endpoint.ApiKey)} }}");
        }

        List<KeyValuePair<string, string?>> values =
        [
            new("model", TomlConfigDocument.String(endpoint.Model)),
            new("model_provider", TomlConfigDocument.String(ProviderId)),
        ];
        if (endpoint.ContextLength > 0)
        {
            // Codex has no metadata for a local model ("Defaulting to fallback metadata"): its window decides when it compacts.
            values.Add(new("model_context_window", Invariant(endpoint.ContextLength)));
        }

        values.Add(new($"[model_providers.{ProviderId}]", string.Join("\n", provider)));
        return values;
    }
}
