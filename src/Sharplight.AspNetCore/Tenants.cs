using System.Security.Cryptography;
using System.Text;
using Microsoft.AspNetCore.Http;

namespace Sharplight.AspNetCore;

/// <summary>
/// Identifies who a request is charged to for fair queuing (<see cref="Llm.Serving.GenerationRequestBase.Tenant"/>): the
/// client-supplied end-user id (OpenAI <c>user</c>, Anthropic <c>metadata.user_id</c>), else the API key, else nobody.
/// </summary>
internal static class Tenants
{
    /// <summary>
    /// The API key of the request (<c>Authorization: Bearer</c> or <c>x-api-key</c>; for a WebSocket handshake, which browsers cannot give headers, also the
    /// subprotocol <c>sharplight-insecure-api-key.&lt;key&gt;</c> or OpenAI's <c>openai-insecure-api-key.&lt;key&gt;</c>), or null.
    /// </summary>
    public static string? PresentedKey(HttpContext http)
    {
        string auth = http.Request.Headers.Authorization.ToString();
        if (auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            return auth[7..].Trim();
        }

        if (http.Request.Headers.TryGetValue("x-api-key", out var k))
        {
            return k.ToString();
        }

        foreach (var offered in http.Request.Headers.SecWebSocketProtocol)
        {
            foreach (var protocol in (offered ?? "").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
            {
                if (protocol.StartsWith(WebSocketKeyProtocolPrefix, StringComparison.Ordinal))
                {
                    return protocol[WebSocketKeyProtocolPrefix.Length..];
                }

                if (protocol.StartsWith(OpenAiWebSocketKeyProtocolPrefix, StringComparison.Ordinal))
                {
                    return protocol[OpenAiWebSocketKeyProtocolPrefix.Length..];
                }
            }
        }

        return null;
    }

    /// <summary>The prefix of the WebSocket subprotocol that carries the API key (<c>sharplight-insecure-api-key.&lt;key&gt;</c>, as OpenAI's Realtime API does it).</summary>
    public const string WebSocketKeyProtocolPrefix = "sharplight-insecure-api-key.";

    /// <summary>OpenAI's form of <see cref="WebSocketKeyProtocolPrefix"/> (browser clients of the Realtime API send it next to <c>realtime</c>).</summary>
    public const string OpenAiWebSocketKeyProtocolPrefix = "openai-insecure-api-key.";

    /// <summary>The tenant of a request; API keys are hashed so they never appear in memory dumps or logs.</summary>
    public static string? Of(HttpContext http, string? user)
    {
        if (!string.IsNullOrEmpty(user))
        {
            return "user:" + user;
        }

        return PresentedKey(http) is { Length: > 0 } key
            ? "key:" + Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(key)))[..16]
            : null;
    }
}
