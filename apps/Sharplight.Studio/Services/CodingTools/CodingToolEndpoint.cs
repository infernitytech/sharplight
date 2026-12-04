using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.CodingTools;

/// <summary>What a coding tool is pointed at: Studio's server, the key it requires and the model the tool asks for.</summary>
/// <param name="BaseUrl">The server's address as a client reaches it, without <c>/v1</c> (e.g. <c>http://127.0.0.1:8080</c>).</param>
/// <param name="ApiKey">The server's API key; empty when the server requires none.</param>
/// <param name="Model">The model id the tool sends (a resident model, or a library model with on-demand loading).</param>
/// <param name="ContextLength">
/// The context (tokens per sequence) the model is loaded with; 0 when unknown. The tools are told so they compact their conversation
/// before the server's limit instead of assuming a cloud model's window (#1006).
/// </param>
internal sealed record CodingToolEndpoint(string BaseUrl, string ApiKey, string Model, int ContextLength = 0)
{
    /// <summary>
    /// The output tokens a tool should ask for at most: an eighth of <see cref="ContextLength"/>, from 4,096 to 32,000 (0 when the context is
    /// unknown). The tools' own defaults (32,000 tokens) take most of a 32k context, and Claude Code compacts once the prompt no longer fits
    /// beside them.
    /// </summary>
    public int MaxOutputTokens => ContextLength <= 0 ? 0 : Math.Clamp(ContextLength / 8, 4096, 32000);

    /// <summary>The address clients on this machine use for a server listening on <paramref name="settings"/>' host and port.</summary>
    public static string ClientBaseUrl(ServerSettings settings)
    {
        var host = settings.Host.Trim();
        host = host switch
        {
            "" or "0.0.0.0" or "*" or "+" => "127.0.0.1",
            "::" or "[::]" => "[::1]",
            _ when host.Contains(':', StringComparison.Ordinal) && !host.StartsWith('[') => $"[{host}]",
            _ => host,
        };
        return $"http://{host}:{settings.Port}";
    }
}
