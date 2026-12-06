using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.TestHost;

namespace Sharplight.Serving.Tests;

/// <summary>A client of the realtime audio WebSockets (<c>/v1/audio/conversation</c>, live <c>/v1/audio/transcriptions</c>) for tests: sends PCM and events, collects what the server sends until it closes.</summary>
internal sealed class ConversationSocket(WebSocket socket) : IDisposable
{
    public WebSocket Socket => socket;

    /// <summary>The JSON events received so far, in order.</summary>
    public List<JsonElement> Events { get; } = [];

    /// <summary>The binary messages received so far, in order.</summary>
    public List<byte[]> Binary { get; } = [];

    public static Task<ConversationSocket> ConnectAsync(TestServer server, string query, string? apiKey = null, params string[] protocols)
        => ConnectToAsync(server, "/v1/audio/conversation" + query, apiKey, protocols);

    public static Task<ConversationSocket> ConnectToAsync(TestServer server, string pathAndQuery, string? apiKey = null, params string[] protocols)
        => ConnectWithHeadersAsync(server, pathAndQuery, apiKey is null ? [] : [("Authorization", "Bearer " + apiKey)], protocols);

    public static async Task<ConversationSocket> ConnectWithHeadersAsync(TestServer server, string pathAndQuery, (string Name, string Value)[] headers, params string[] protocols)
    {
        var client = server.CreateWebSocketClient();
        client.ConfigureRequest = request =>
        {
            foreach (var (name, value) in headers)
            {
                request.Headers[name] = value;
            }
        };
        foreach (var protocol in protocols)
        {
            client.SubProtocols.Add(protocol);
        }

        var socket = await client.ConnectAsync(new Uri("ws://localhost" + pathAndQuery), TestContext.Current.CancellationToken);
        return new ConversationSocket(socket);
    }

    /// <summary>16-bit little-endian PCM of <paramref name="samples"/>.</summary>
    public static byte[] Pcm16(float[] samples)
    {
        var bytes = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            short s = (short)Math.Clamp((int)MathF.Round(samples[i] * short.MaxValue), short.MinValue, short.MaxValue);
            bytes[2 * i] = (byte)s;
            bytes[(2 * i) + 1] = (byte)(s >> 8);
        }

        return bytes;
    }

    public Task SendBinaryAsync(byte[] bytes) => socket.SendAsync(bytes, WebSocketMessageType.Binary, true, TestContext.Current.CancellationToken);

    public Task SendEventAsync(string json) => socket.SendAsync(Encoding.UTF8.GetBytes(json), WebSocketMessageType.Text, true, TestContext.Current.CancellationToken);

    /// <summary>Receives the next message: a JSON event (added to <see cref="Events"/>) or binary (added to <see cref="Binary"/>); null when the server closed.</summary>
    public async Task<JsonElement?> ReceiveAsync()
    {
        var buffer = new byte[1 << 16];
        using var message = new MemoryStream();
        WebSocketReceiveResult result;
        do
        {
            result = await socket.ReceiveAsync(buffer, TestContext.Current.CancellationToken);
            if (result.MessageType == WebSocketMessageType.Close)
            {
                if (socket.State == WebSocketState.CloseReceived)
                {
                    await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "bye", TestContext.Current.CancellationToken);
                }

                return null;
            }

            message.Write(buffer, 0, result.Count);
        }
        while (!result.EndOfMessage);

        if (result.MessageType == WebSocketMessageType.Binary)
        {
            Binary.Add(message.ToArray());
            return default(JsonElement);
        }

        var element = JsonDocument.Parse(message.ToArray()).RootElement.Clone();
        Events.Add(element);
        return element;
    }

    /// <summary>Receives until the event of <paramref name="type"/> arrives (returned) or the server closes (null).</summary>
    public async Task<JsonElement?> ReceiveUntilAsync(string type)
    {
        while (await ReceiveAsync() is { } next)
        {
            if (next.ValueKind == JsonValueKind.Object && next.GetProperty("type").GetString() == type)
            {
                return next;
            }
        }

        return null;
    }

    /// <summary>Receives everything until the server closes.</summary>
    public async Task DrainAsync()
    {
        while (await ReceiveAsync() is not null)
        {
        }
    }

    public IEnumerable<JsonElement> OfType(string type) => Events.Where(e => e.GetProperty("type").GetString() == type);

    public void Dispose() => socket.Dispose();
}
