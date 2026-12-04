namespace Sharplight.Studio.Services.CodingTools;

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
            + "},\"models\":{" + model + ":{\"name\":" + model
            // The model's window and output budget, so OpenCode compacts before the server's limit and asks for no more than fits.
            + (endpoint.ContextLength > 0
                ? ",\"limit\":{\"context\":" + Invariant(endpoint.ContextLength) + ",\"output\":" + Invariant(endpoint.MaxOutputTokens) + "}"
                : "")
            + "}}}";
        return
        [
            new("model", JsonConfigDocument.String(ProviderId + "/" + endpoint.Model)),
            new("provider/" + ProviderId, JsonConfigDocument.Raw(System.Text.Json.Nodes.JsonNode.Parse(provider))),
        ];
    }
}
