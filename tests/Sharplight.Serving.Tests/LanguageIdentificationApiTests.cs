using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The server's spoken-language identifier (#2876, <see cref="SharplightServerOptions.LanguageIdentificationModel"/>): transcription requests without a language to a
/// recognizer that needs one run with the identified language on <c>/v1/audio/transcriptions</c> (upload and live WebSocket) and <c>/v1/realtime</c>, and the
/// identifier's lease ends with the request.
/// </summary>
public sealed class LanguageIdentificationApiTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static float[] Tone(int samples) => [.. Enumerable.Range(0, samples).Select(i => MathF.Sin(i * 0.05f) * 0.5f)];

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App { get; init; }

        public required ModelHost Host { get; init; }

        public FakeSpeechRecognizer Recognizer { get; } = new() { SupportedLanguages = ["en", "de"] };

        public FakeLanguageIdentifier Identifier { get; } = new("de");

        public int IdentifierLeases => Host.Get("lang-id")!.ActiveLeases;

        public async Task WaitForReleaseAsync()
        {
            for (int i = 0; i < 100 && IdentifierLeases > 0; i++)
            {
                await Task.Delay(20, Ct);
            }
        }

        public async ValueTask DisposeAsync()
        {
            await App.StopAsync();
            await App.DisposeAsync();
            Host.Dispose();
        }
    }

    private static async Task<Server> StartAsync(string? identifier = "lang-id")
    {
        var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(host, o =>
        {
            o.ServeHostModels = true;
            o.LanguageIdentificationModel = identifier;
        });
        builder.Services.AddSingleton(new AudioApiOptions { LiveTranscriptionQueueTimeout = TimeSpan.Zero });
        var app = builder.Build();
        app.UseWebSockets();
        app.UseSharplightServer();
        app.MapSharplightServer();
        var server = new Server { App = app, Host = host };
        host.Register(new ModelRegistration
        {
            Name = "stt",
            Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new TaskClientInstance([server.Recognizer], 0, HostedModelKind.TaskModel, ownsClients: false)),
        });
        host.Register(new ModelRegistration
        {
            Name = "lang-id",
            Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new TaskClientInstance([server.Identifier], 0, HostedModelKind.TaskModel, ownsClients: false)),
        });
        await app.StartAsync(Ct);
        return server;
    }

    private static async Task<HttpResponseMessage> PostAsync(Server server, params (string Name, string Value)[] fields)
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(Tone(16000), 16000));
        var form = new MultipartFormDataContent { { new ByteArrayContent(wav.ToArray()), "file", "audio.wav" } };
        foreach (var (name, value) in fields)
        {
            form.Add(new StringContent(value), name);
        }

        return await server.App.GetTestClient().PostAsync("/v1/audio/transcriptions", form, Ct);
    }

    [Fact]
    public async Task Uploads_without_a_language_run_with_the_identified_one()
    {
        await using var server = await StartAsync();
        var response = await PostAsync(server, ("model", "stt"), ("response_format", "verbose_json"));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using (var body = JsonDocument.Parse(await response.Content.ReadAsStringAsync(Ct)))
        {
            Assert.Equal("de", body.RootElement.GetProperty("language").GetString());
        }

        Assert.Equal("de", server.Recognizer.LastOptions!.Language);
        Assert.Equal(1, server.Identifier.Calls);
        await PostAsync(server, ("model", "stt"), ("language", "auto"), ("stream", "true"));
        Assert.Equal("de", server.Recognizer.LastOptions!.Language);
        Assert.Equal(2, server.Identifier.Calls);

        // A named language and translations skip it.
        await PostAsync(server, ("model", "stt"), ("language", "en"));
        Assert.Equal("en", server.Recognizer.LastOptions!.Language);
        Assert.Equal(2, server.Identifier.Calls);
        await server.WaitForReleaseAsync();
        Assert.Equal(0, server.IdentifierLeases);
    }

    [Fact]
    public async Task Without_a_served_identifier_requests_reach_the_recognizer_unchanged()
    {
        await using var server = await StartAsync(identifier: "missing");
        var response = await PostAsync(server, ("model", "stt"));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Null(server.Recognizer.LastOptions!.Language);
        Assert.Equal(0, server.Identifier.Calls);
    }

    [Fact]
    public async Task A_live_stream_without_a_language_runs_with_the_identified_one()
    {
        await using var server = await StartAsync();
        using (var socket = await ConversationSocket.ConnectToAsync(server.App.GetTestServer(), "/v1/audio/transcriptions?model=stt&update_interval=30&agreement_passes=1"))
        {
            await socket.ReceiveUntilAsync("session.created");
            Assert.Equal(1, server.IdentifierLeases);
            await socket.SendBinaryAsync(ConversationSocket.Pcm16(Tone(32000)));
            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
            Assert.Empty(socket.OfType("error"));
            Assert.Equal("de", Assert.Single(socket.OfType("transcript.done")).GetProperty("language").GetString());
        }

        Assert.Equal("de", server.Recognizer.LastOptions!.Language);
        Assert.Equal(1, server.Identifier.Calls);
        await server.WaitForReleaseAsync();
        Assert.Equal(0, server.IdentifierLeases);
    }

    [Fact]
    public async Task A_realtime_turn_without_a_language_runs_with_the_identified_one()
    {
        await using var server = await StartAsync();
        using (var socket = await ConversationSocket.ConnectWithHeadersAsync(server.App.GetTestServer(), "/v1/realtime?intent=transcription&model=stt", [], "realtime"))
        {
            await socket.ReceiveUntilAsync("session.created");
            var pcm = Convert.ToBase64String(ConversationSocket.Pcm16(Tone(48000)));
            await socket.SendEventAsync($$"""{"type":"input_audio_buffer.append","audio":"{{pcm}}"}""");
            await socket.SendEventAsync("""{"type":"input_audio_buffer.commit"}""");
            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
            Assert.Empty(socket.OfType("error"));
        }

        Assert.Equal("de", server.Recognizer.LastOptions!.Language);
        Assert.True(server.Identifier.Calls >= 1);
        await server.WaitForReleaseAsync();
        Assert.Equal(0, server.IdentifierLeases);
    }
}
