using System.Net;
using System.Net.Security;
using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The audio WebSockets over HTTP/2 (RFC 8441 extended CONNECT, which Kestrel offers over TLS and browsers and HTTP/2-only proxies use): live transcription and
/// live conversation answer it like the HTTP/1.1 GET upgrade.
/// </summary>
public sealed class AudioWebSocketHttp2Tests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Theory]
    [InlineData("/v1/audio/conversation?listen_after=0&chunk_frames=1")]
    [InlineData("/v1/audio/transcriptions")]
    public async Task WebSocket_opens_over_HTTP2(string pathAndQuery)
    {
        using var certificate = SelfSigned();
        var builder = WebApplication.CreateBuilder();
        builder.Logging.ClearProviders();
        builder.WebHost.ConfigureKestrel(kestrel => kestrel.Listen(IPAddress.Loopback, 0, listen =>
        {
            listen.Protocols = HttpProtocols.Http1AndHttp2;
            listen.UseHttps(certificate);
        }));
        builder.Services.AddSharplightSpeechConversation(new FakeSpeechConversation("moshi"));
        builder.Services.AddSharplightSpeechRecognizer(new FakeSpeechRecognizer(), "whisper-1");
        await using var app = builder.Build();
        app.UseWebSockets();
        app.MapSharplightAudio();
        await app.StartAsync(Ct);

        using var handler = new SocketsHttpHandler
        {
            SslOptions = new SslClientAuthenticationOptions
            {
                ApplicationProtocols = [SslApplicationProtocol.Http2],
                RemoteCertificateValidationCallback = (_, _, _, _) => true,
            },
        };
        using var invoker = new HttpMessageInvoker(handler);
        using var socket = new ClientWebSocket();
        socket.Options.HttpVersion = HttpVersion.Version20;
        socket.Options.HttpVersionPolicy = HttpVersionPolicy.RequestVersionExact;
        socket.Options.CollectHttpResponseDetails = true;
        var target = new UriBuilder(new Uri(new Uri(app.Urls.First()), pathAndQuery)) { Scheme = "wss" }.Uri;
        await socket.ConnectAsync(target, invoker, Ct);

        // HTTP/2 accepts with 200 (HTTP/1.1 would be 101).
        Assert.Equal(HttpStatusCode.OK, socket.HttpStatusCode);
        using var session = new ConversationSocket(socket);
        Assert.NotNull(await session.ReceiveUntilAsync("session.created"));
        await session.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await session.DrainAsync();
        Assert.Equal(WebSocketCloseStatus.NormalClosure, socket.CloseStatus);
        await app.StopAsync(Ct);
    }

    private static X509Certificate2 SelfSigned()
    {
        using var key = RSA.Create(2048);
        var request = new CertificateRequest("CN=localhost", key, HashAlgorithmName.SHA256, RSASignaturePadding.Pkcs1);
        using var created = request.CreateSelfSigned(DateTimeOffset.UtcNow.AddDays(-1), DateTimeOffset.UtcNow.AddDays(1));
        return X509CertificateLoader.LoadPkcs12(created.Export(X509ContentType.Pfx), null);
    }
}
