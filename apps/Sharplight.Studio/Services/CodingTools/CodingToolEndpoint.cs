using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.CodingTools;

/// <summary>What a coding tool is pointed at: Studio's server, the key it requires and the model the tool asks for.</summary>
/// <param name="BaseUrl">The server's address as a client reaches it, without <c>/v1</c> (e.g. <c>http://127.0.0.1:8080</c>).</param>
/// <param name="ApiKey">The server's API key; empty when the server requires none.</param>
/// <param name="Model">The model id the tool sends (a resident model, or a library model with on-demand loading).</param>
internal sealed record CodingToolEndpoint(string BaseUrl, string ApiKey, string Model)
{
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
