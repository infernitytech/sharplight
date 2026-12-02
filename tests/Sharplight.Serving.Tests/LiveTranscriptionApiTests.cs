using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Live transcription over the <c>/v1/audio/transcriptions</c> WebSocket (#958) with <see cref="FakeSpeechRecognizer"/>, which gets the default
/// <c>TranscribeLiveAsync</c> (re-decoding with local agreement).
/// </summary>
public sealed class LiveTranscriptionApiTests : IAsyncLifetime
{
    private readonly FakeSpeechRecognizer _recognizer = new();
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public async ValueTask InitializeAsync()
    {
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightSpeechRecognizer(_recognizer, "whisper-1", m => m.LiveTranscriptionQueueTimeout = TimeSpan.Zero);
        _app = builder.Build();
        _app.UseWebSockets();
        _app.MapSharplightAudio();
        await _app.StartAsync(Ct);
        _client = _app.GetTestClient();
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
    }

    private static float[] Tone(int samples) => [.. Enumerable.Range(0, samples).Select(i => MathF.Sin(i * 0.05f) * 0.5f)];

    private Task<ConversationSocket> ConnectAsync(string query) => ConversationSocket.ConnectToAsync(_app.GetTestServer(), "/v1/audio/transcriptions" + query);

    [Fact]
    public async Task WebSocket_TranscribesTheAudioAndEndsWithDone()
    {
        using var socket = await ConnectAsync("?model=whisper-1&language=de&input_sample_rate=8000&update_interval=30&agreement_passes=1");
        var created = await socket.ReceiveUntilAsync("session.created");
        var session = created!.Value.GetProperty("session");
        Assert.Equal("whisper-1", session.GetProperty("model").GetString());
        Assert.Equal(16000, session.GetProperty("sample_rate").GetInt32());
        Assert.Equal(8000, session.GetProperty("input_sample_rate").GetInt32());
        Assert.Equal(30, session.GetProperty("update_interval").GetDouble());
        Assert.Equal("de", session.GetProperty("language").GetString());

        // One second at 8 kHz in three messages, the second split inside a sample, the last as a JSON event.
        var pcm = ConversationSocket.Pcm16(Tone(8000));
        await socket.SendBinaryAsync(pcm[..5001]);
        await socket.SendBinaryAsync(pcm[5001..12000]);
        await socket.SendEventAsync($$"""{"type":"input_audio_buffer.append","audio":"{{Convert.ToBase64String(pcm[12000..])}}"}""");
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();

        Assert.Equal(WebSocketCloseStatus(), socket.Socket.CloseStatus);
        var finals = socket.OfType("transcript.final").ToList();
        Assert.NotEmpty(finals);
        Assert.Equal("Hello world.", string.Concat(finals.Select(f => f.GetProperty("text").GetString())).Trim());
        Assert.Equal(0.1, finals[0].GetProperty("start").GetDouble(), 3);   // the fake's first word time (live passes ask for word times)
        Assert.Equal(1.0, finals[^1].GetProperty("end").GetDouble(), 2);
        Assert.Equal(1.0, finals[^1].GetProperty("received").GetDouble(), 2);
        Assert.Equal(JsonValueKind.Array, finals[0].GetProperty("words").ValueKind);
        var done = Assert.Single(socket.OfType("transcript.done"));
        Assert.Equal("Hello world.", done.GetProperty("text").GetString());
        Assert.Equal("transcript.done", socket.Events[^1].GetProperty("type").GetString());
        Assert.Empty(socket.OfType("error"));

        Assert.Equal("de", _recognizer.LastOptions!.Language);
        Assert.Equal(16000, _recognizer.LastAudio!.SampleRate);
        Assert.Equal(16000, _recognizer.LastAudio.FrameCount);   // resampled from 8 kHz
    }

    [Fact]
    public async Task WebSocket_SendsPartialTextBeforeTheInputEnds()
    {
        using var socket = await ConnectAsync("?update_interval=0.25");
        var pcm = ConversationSocket.Pcm16(Tone(16000));
        await socket.SendBinaryAsync(pcm[..16000]);   // 0.5 s: past the first update interval
        var partial = await socket.ReceiveUntilAsync("transcript.partial");
        Assert.NotNull(partial);
        Assert.Contains("Hello", partial.Value.GetProperty("text").GetString());

        await socket.SendBinaryAsync(pcm[16000..]);
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
        Assert.Contains("Hello", Assert.Single(socket.OfType("transcript.done")).GetProperty("text").GetString());
        Assert.NotEmpty(socket.OfType("transcript.final"));
    }

    [Fact]
    public async Task SessionUpdate_ChangesTheSettingsBeforeTheFirstAudioOnly()
    {
        using var socket = await ConnectAsync("?partial_results=false");
        await socket.SendEventAsync("""{"type":"session.update","session":{"language":"fr","prompt":"Names: Ada.","update_interval":30,"agreement_passes":1}}""");
        var updated = await socket.ReceiveUntilAsync("session.updated");
        Assert.Equal("fr", updated!.Value.GetProperty("session").GetProperty("language").GetString());
        Assert.False(updated.Value.GetProperty("session").GetProperty("partial_results").GetBoolean());

        await socket.SendEventAsync("""{"type":"session.update","session":{"update_interval":100}}""");
        var invalid = await socket.ReceiveUntilAsync("error");
        Assert.Contains("update_interval", invalid!.Value.GetProperty("error").GetProperty("message").GetString());

        await socket.SendBinaryAsync(ConversationSocket.Pcm16(Tone(16000)));
        await socket.SendEventAsync("""{"type":"session.update","session":{"language":"en"}}""");
        var late = await socket.ReceiveUntilAsync("error");
        Assert.Equal("session_started", late!.Value.GetProperty("error").GetProperty("code").GetString());
        await socket.SendEventAsync("""{"type":"nope"}""");
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();

        Assert.Contains(socket.OfType("error"), e => e.GetProperty("error").GetProperty("code").GetString() == "unknown_event");
        Assert.Empty(socket.OfType("transcript.partial"));
        Assert.Equal("Hello world.", Assert.Single(socket.OfType("transcript.done")).GetProperty("text").GetString());
        Assert.Equal("fr", _recognizer.LastOptions!.Language);
    }

    [Fact]
    public async Task OneLiveTranscriptionPerRecognizer_UploadsStillRun()
    {
        using (var socket = await ConnectAsync("?update_interval=30"))
        {
            await socket.ReceiveUntilAsync("session.created");
            var busy = await Assert.ThrowsAnyAsync<Exception>(() => ConnectAsync(""));
            Assert.Contains("429", busy.Message);

            // Uploaded files are not gated: the recognizer queues them between passes.
            using var form = new MultipartFormDataContent { { new ByteArrayContent(Wav()), "file", "a.wav" } };
            using var upload = await _client.PostAsync("/v1/audio/transcriptions", form, Ct);
            Assert.Equal(HttpStatusCode.OK, upload.StatusCode);

            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
            Assert.Equal("", Assert.Single(socket.OfType("transcript.done")).GetProperty("text").GetString());
        }

        // The recognizer comes back once the server has wound the session down.
        for (int i = 0; ; i++)
        {
            try
            {
                using var next = await ConnectAsync("");
                Assert.NotNull(await next.ReceiveUntilAsync("session.created"));
                await next.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
                await next.DrainAsync();
                break;
            }
            catch (Exception) when (i < 50)
            {
                await Task.Delay(50, Ct);
            }
        }
    }

    [Fact]
    public async Task PlainGetAndInvalidSettings_AreRefused()
    {
        using var get = await _client.GetAsync("/v1/audio/transcriptions", Ct);
        Assert.Equal(HttpStatusCode.BadRequest, get.StatusCode);
        Assert.Contains("WebSocket", await get.Content.ReadAsStringAsync(Ct));

        var interval = await Assert.ThrowsAnyAsync<Exception>(() => ConnectAsync("?update_interval=0"));
        Assert.Contains("400", interval.Message);
    }

    private static System.Net.WebSockets.WebSocketCloseStatus WebSocketCloseStatus() => System.Net.WebSockets.WebSocketCloseStatus.NormalClosure;

    private static byte[] Wav()
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(Tone(16000), 16000));
        return wav.ToArray();
    }
}
