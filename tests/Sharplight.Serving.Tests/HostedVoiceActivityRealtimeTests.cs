using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// OpenAI Realtime transcription (<c>/v1/realtime</c>) with a voice-activity model of the host (#1786): the client names it (<c>?vad_model=</c>, <c>turn_detection.model</c>)
/// or the server's default (<see cref="SharplightServerOptions.VoiceActivityModel"/>) applies when served; the session holds its lease.
/// </summary>
public sealed class HostedVoiceActivityRealtimeTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static float[] Tone(int samples) => [.. Enumerable.Range(0, samples).Select(i => MathF.Sin(i * 0.05f) * 0.5f)];

    // Loud sign-flipping noise: speech by level (RMS 0.5), not to FakeVoiceActivityDetector.
    private static float[] Noise(int samples) => [.. Enumerable.Range(0, samples).Select(i => i % 2 == 0 ? 0.5f : -0.5f)];

    private static string Append(float[] samples) => $$"""{"type":"input_audio_buffer.append","audio":"{{Convert.ToBase64String(ConversationSocket.Pcm16(samples))}}"}""";

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App { get; init; }

        public required ModelHost Host { get; init; }

        public FakeVoiceActivityDetector Detector { get; } = new();

        public int VadLeases => Host.Get("vad")!.ActiveLeases;

        public Task<ConversationSocket> ConnectAsync(string query) => ConversationSocket.ConnectWithHeadersAsync(App.GetTestServer(), "/v1/realtime" + query, [], "realtime");

        public async ValueTask DisposeAsync()
        {
            await App.StopAsync();
            await App.DisposeAsync();
            Host.Dispose();
        }
    }

    private static async Task<Server> StartAsync(string? defaultVad = null)
    {
        var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(host, o =>
        {
            o.ServeHostModels = true;
            o.VoiceActivityModel = defaultVad;
        });
        builder.Services.AddSingleton(new AudioApiOptions { LiveTranscriptionQueueTimeout = TimeSpan.Zero });
        var app = builder.Build();
        app.UseSharplightServer();
        app.MapSharplightServer();
        var server = new Server { App = app, Host = host };
        host.Register(new ModelRegistration
        {
            Name = "stt",
            Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new TaskClientInstance([new FakeSpeechRecognizer()], 0, HostedModelKind.TaskModel)),
        });
        host.Register(new ModelRegistration
        {
            Name = "vad",
            Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new TaskClientInstance([server.Detector], 0, HostedModelKind.TaskModel, ownsClients: false)),
        });
        await app.StartAsync(Ct);
        return server;
    }

    // 24 kHz: 0.5 s loud noise, 1 s tone, 1 s noise, then the end of the input.
    private static async Task SendNoiseToneNoiseAsync(ConversationSocket socket)
    {
        float[] audio = [.. Noise(12000), .. Tone(24000), .. Noise(24000)];
        for (int offset = 0; offset < audio.Length; offset += 4800)
        {
            await socket.SendEventAsync(Append(audio[offset..Math.Min(audio.Length, offset + 4800)]));
        }

        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
    }

    // The detector's turn starts at the tone (500 ms less the 300 ms prefix); the level's at 0 on the noise.
    private static bool DetectorTurn(ConversationSocket socket, int offsetMs = 0)
        => socket.OfType("input_audio_buffer.speech_started").FirstOrDefault() is { ValueKind: System.Text.Json.JsonValueKind.Object } started
            && started.GetProperty("audio_start_ms").GetInt32() - offsetMs is >= 160 and <= 240;

    [Fact]
    public async Task QueryVadModel_ClassifiesTheTurns_AndIsLeasedForTheSession()
    {
        await using var server = await StartAsync();
        using (var socket = await server.ConnectAsync("?intent=transcription&model=stt&vad_model=vad&update_interval=30&agreement_passes=1"))
        {
            var created = (await socket.ReceiveUntilAsync("session.created"))!.Value;
            Assert.Equal("vad", created.GetProperty("session").GetProperty("audio").GetProperty("input").GetProperty("turn_detection").GetProperty("model").GetString());
            Assert.Equal(1, server.VadLeases);
            await SendNoiseToneNoiseAsync(socket);
            Assert.True(DetectorTurn(socket), "the detector's turn");
            Assert.Single(socket.OfType("input_audio_buffer.speech_stopped"));
            Assert.Empty(socket.OfType("error"));
            Assert.True(server.Detector.Calls > 0);
        }

        // Released with the session (the server side ends after the socket closed).
        for (int i = 0; i < 100 && server.VadLeases > 0; i++)
        {
            await Task.Delay(20, Ct);
        }

        Assert.Equal(0, server.VadLeases);
    }

    [Fact]
    public async Task UnknownVadModels_AreRefused_BeforeTheUpgradeOrAsAnErrorEvent()
    {
        await using var server = await StartAsync();
        var unknown = await Assert.ThrowsAnyAsync<Exception>(() => server.ConnectAsync("?intent=transcription&model=stt&vad_model=nope"));
        Assert.Contains("404", unknown.Message);
        var wrongKind = await Assert.ThrowsAnyAsync<Exception>(() => server.ConnectAsync("?intent=transcription&model=stt&vad_model=stt"));
        Assert.Contains("404", wrongKind.Message);

        using var socket = await server.ConnectAsync("?intent=transcription&model=stt");
        await socket.ReceiveUntilAsync("session.created");
        await socket.SendEventAsync("""{"type":"session.update","session":{"type":"transcription","audio":{"input":{"turn_detection":{"type":"server_vad","model":"nope"}}}}}""");
        var error = (await socket.ReceiveUntilAsync("error"))!.Value.GetProperty("error");
        Assert.Equal("model_not_found", error.GetProperty("code").GetString());
        Assert.Equal(0, server.VadLeases);
    }

    [Fact]
    public async Task SessionTurnDetectionModel_AppliesBeforeTheFirstAudio_NotAfter()
    {
        await using var server = await StartAsync();
        using var socket = await server.ConnectAsync("?intent=transcription&update_interval=30&agreement_passes=1");
        await socket.ReceiveUntilAsync("session.created");
        // The recognizer is named in the session (bound lazily); the detector by Sharplight's turn_detection.model.
        await socket.SendEventAsync("""
            {"type":"session.update","session":{"type":"transcription","audio":{"input":{"transcription":{"model":"stt"},"turn_detection":{"type":"server_vad","model":"vad"}}}}}
            """);
        var updated = (await socket.ReceiveUntilAsync("session.updated"))!.Value;
        Assert.Equal("vad", updated.GetProperty("session").GetProperty("audio").GetProperty("input").GetProperty("turn_detection").GetProperty("model").GetString());
        Assert.Equal(1, server.VadLeases);

        await socket.SendEventAsync(Append(Noise(4800)));
        await socket.SendEventAsync("""{"type":"session.update","session":{"turn_detection":{"type":"server_vad","model":null}}}""");
        Assert.Contains("voice activity model cannot change", (await socket.ReceiveUntilAsync("error"))!.Value.GetProperty("error").GetProperty("message").GetString());

        await SendNoiseToneNoiseAsync(socket);
        // After the 200 ms of noise sent first.
        Assert.True(DetectorTurn(socket, offsetMs: 200), "the detector's turn");
        Assert.True(server.Detector.Calls > 0);
    }

    [Fact]
    public async Task TurningTurnDetectionOffAfterTheFirstAudio_KeepsTheNamedModel()
    {
        await using var server = await StartAsync();
        using var socket = await server.ConnectAsync("?intent=transcription&model=stt&vad_model=vad&update_interval=30&agreement_passes=1");
        await socket.ReceiveUntilAsync("session.created");
        await socket.SendEventAsync(Append(Noise(4800)));
        await socket.SendEventAsync("""{"type":"session.update","session":{"type":"transcription","audio":{"input":{"turn_detection":null}}}}""");
        var off = (await socket.ReceiveUntilAsync("session.updated"))!.Value;
        Assert.Equal(System.Text.Json.JsonValueKind.Null, off.GetProperty("session").GetProperty("audio").GetProperty("input").GetProperty("turn_detection").ValueKind);
        await socket.SendEventAsync("""{"type":"session.update","session":{"type":"transcription","audio":{"input":{"turn_detection":{"type":"server_vad"}}}}}""");
        var on = (await socket.ReceiveUntilAsync("session.updated"))!.Value;
        Assert.Equal("vad", on.GetProperty("session").GetProperty("audio").GetProperty("input").GetProperty("turn_detection").GetProperty("model").GetString());
        Assert.Empty(socket.OfType("error"));
        Assert.Equal(1, server.VadLeases);
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
    }

    [Fact]
    public async Task ServerDefault_AppliesWhenServed_AndIsSkippedWhenNot()
    {
        await using (var server = await StartAsync(defaultVad: "vad"))
        {
            using var socket = await server.ConnectAsync("?intent=transcription&model=stt&update_interval=30&agreement_passes=1");
            await socket.ReceiveUntilAsync("session.created");
            await SendNoiseToneNoiseAsync(socket);
            Assert.True(DetectorTurn(socket), "the default model's turn");
            Assert.True(server.Detector.Calls > 0);
            Assert.Empty(socket.OfType("error"));
        }

        // A default this server does not serve (another node holds it): the level decides, no error.
        await using (var server = await StartAsync(defaultVad: "elsewhere"))
        {
            using var socket = await server.ConnectAsync("?intent=transcription&model=stt&update_interval=30&agreement_passes=1");
            await socket.ReceiveUntilAsync("session.created");
            await SendNoiseToneNoiseAsync(socket);
            var started = socket.OfType("input_audio_buffer.speech_started").First();
            Assert.Equal(0, started.GetProperty("audio_start_ms").GetInt32());
            Assert.Equal(0, server.Detector.Calls);
            Assert.Empty(socket.OfType("error"));
        }
    }
}
