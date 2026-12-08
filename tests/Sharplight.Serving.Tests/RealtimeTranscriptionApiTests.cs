using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Speech;

namespace Sharplight.Serving.Tests;

/// <summary>
/// OpenAI's Realtime transcription WebSocket (<c>/v1/realtime?intent=transcription</c>, #1773) with <see cref="FakeSpeechRecognizer"/>, which answers every turn with
/// "Hello world." through the default <c>TranscribeLiveAsync</c>.
/// </summary>
public sealed class RealtimeTranscriptionApiTests : IAsyncLifetime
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

    private static string Append(float[] samples) => $$"""{"type":"input_audio_buffer.append","audio":"{{Convert.ToBase64String(ConversationSocket.Pcm16(samples))}}"}""";

    private Task<ConversationSocket> ConnectAsync(string query, params (string Name, string Value)[] headers)
        => ConversationSocket.ConnectWithHeadersAsync(_app.GetTestServer(), "/v1/realtime" + query, headers, "realtime");

    [Fact]
    public async Task ManualCommits_TranscribeEachTurnAsItsOwnItem()
    {
        using var socket = await ConnectAsync("?intent=transcription&update_interval=30&agreement_passes=1");
        Assert.Equal("realtime", socket.Socket.SubProtocol);
        var created = (await socket.ReceiveUntilAsync("session.created"))!.Value.GetProperty("session");
        Assert.Equal("transcription", created.GetProperty("type").GetString());
        Assert.Equal(24000, created.GetProperty("audio").GetProperty("input").GetProperty("format").GetProperty("rate").GetInt32());
        Assert.Equal("server_vad", created.GetProperty("audio").GetProperty("input").GetProperty("turn_detection").GetProperty("type").GetString());

        // OpenAI's GA shape: a 16 kHz input, a model name of OpenAI's (served by the only recognizer), the client commits.
        await socket.SendEventAsync("""
            {"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":16000},
             "transcription":{"model":"gpt-4o-transcribe","language":"de","prompt":"Names: Ada."},"turn_detection":null}}}}
            """);
        var input = (await socket.ReceiveUntilAsync("session.updated"))!.Value.GetProperty("session").GetProperty("audio").GetProperty("input");
        Assert.Equal(16000, input.GetProperty("format").GetProperty("rate").GetInt32());
        Assert.Equal(JsonValueKind.Null, input.GetProperty("turn_detection").ValueKind);
        Assert.Equal("de", input.GetProperty("transcription").GetProperty("language").GetString());

        await socket.SendEventAsync(Append(Tone(16000)));
        await socket.SendEventAsync("""{"type":"input_audio_buffer.commit"}""");
        var first = (await socket.ReceiveUntilAsync("conversation.item.input_audio_transcription.completed"))!.Value;
        var firstId = first.GetProperty("item_id").GetString();
        Assert.Equal("Hello world.", first.GetProperty("transcript").GetString());
        Assert.Equal(1.0, first.GetProperty("usage").GetProperty("seconds").GetDouble(), 3);
        var deltas = socket.OfType("conversation.item.input_audio_transcription.delta").ToList();
        Assert.All(deltas, d => Assert.Equal(firstId, d.GetProperty("item_id").GetString()));
        Assert.Equal("Hello world.", string.Concat(deltas.Select(d => d.GetProperty("delta").GetString())));
        var committed = Assert.Single(socket.OfType("input_audio_buffer.committed"));
        Assert.Equal(firstId, committed.GetProperty("item_id").GetString());
        Assert.Equal(JsonValueKind.Null, committed.GetProperty("previous_item_id").ValueKind);
        Assert.StartsWith("event_", committed.GetProperty("event_id").GetString());
        Assert.Equal("de", _recognizer.LastOptions!.Language);
        Assert.Equal("Names: Ada.", _recognizer.LastOptions.Prompt);

        // A cleared turn is dropped; an empty commit is refused; the next turn names the first as its predecessor.
        await socket.SendEventAsync(Append(Tone(8000)));
        await socket.SendEventAsync("""{"type":"input_audio_buffer.clear"}""");
        Assert.NotNull(await socket.ReceiveUntilAsync("input_audio_buffer.cleared"));
        await socket.SendEventAsync("""{"type":"input_audio_buffer.commit"}""");
        Assert.Equal("input_audio_buffer_commit_empty", (await socket.ReceiveUntilAsync("error"))!.Value.GetProperty("error").GetProperty("code").GetString());

        await socket.SendBinaryAsync(ConversationSocket.Pcm16(Tone(16000)));
        await socket.SendEventAsync("""{"type":"input_audio_buffer.commit"}""");
        var second = (await socket.ReceiveUntilAsync("conversation.item.input_audio_transcription.completed"))!.Value;
        Assert.Equal("Hello world.", second.GetProperty("transcript").GetString());
        var secondCommit = socket.OfType("input_audio_buffer.committed").Last();
        Assert.Equal(firstId, secondCommit.GetProperty("previous_item_id").GetString());
        Assert.NotEqual(firstId, second.GetProperty("item_id").GetString());
        Assert.Equal(2, socket.OfType("conversation.item.input_audio_transcription.completed").Count());
    }

    [Fact]
    public async Task ServerVad_EndsATurnAfterTheSilence()
    {
        using var socket = await ConnectAsync("?intent=transcription&model=whisper-1&update_interval=30&agreement_passes=1");
        Assert.Equal("whisper-1", (await socket.ReceiveUntilAsync("session.created"))!.Value.GetProperty("session").GetProperty("audio").GetProperty("input")
            .GetProperty("transcription").GetProperty("model").GetString());

        // 24 kHz (OpenAI's default): 0.5 s silence, 1 s speech, 1 s silence (more than the default 500 ms).
        float[] audio = [.. new float[12000], .. Tone(24000), .. new float[24000]];
        for (int offset = 0; offset < audio.Length; offset += 4800)
        {
            await socket.SendEventAsync(Append(audio[offset..Math.Min(audio.Length, offset + 4800)]));
        }

        var completed = (await socket.ReceiveUntilAsync("conversation.item.input_audio_transcription.completed"))!.Value;
        Assert.Equal("Hello world.", completed.GetProperty("transcript").GetString());
        var started = Assert.Single(socket.OfType("input_audio_buffer.speech_started"));
        Assert.Equal(200, started.GetProperty("audio_start_ms").GetInt32());   // the speech at 500 ms less the 300 ms prefix padding
        var stopped = Assert.Single(socket.OfType("input_audio_buffer.speech_stopped"));
        Assert.InRange(stopped.GetProperty("audio_end_ms").GetInt32(), 1990, 2030);   // 500 ms after the speech ended at 1,500 ms
        Assert.Equal(started.GetProperty("item_id").GetString(), completed.GetProperty("item_id").GetString());
        Assert.Equal(16000, _recognizer.LastAudio!.SampleRate);   // resampled from 24 kHz

        // The client's close ends the session without another turn.
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
        Assert.Single(socket.OfType("conversation.item.input_audio_transcription.completed"));
        Assert.Empty(socket.OfType("error"));
    }

    // Loud sign-flipping noise: speech by level (RMS 0.5), not to FakeVoiceActivityDetector.
    private static float[] Noise(int samples) => [.. Enumerable.Range(0, samples).Select(i => i % 2 == 0 ? 0.5f : -0.5f)];

    private static async Task<WebApplication> StartAsync(Action<IServiceCollection> configure)
    {
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        configure(builder.Services);
        var app = builder.Build();
        app.UseWebSockets();
        app.MapSharplightAudio();
        await app.StartAsync(Ct);
        return app;
    }

    [Fact]
    public async Task ServerVad_UsesTheRegisteredVoiceActivityDetector_NotTheLevel()
    {
        // #1780: with an IVoiceActivityDetector in the container, loud noise opens no turn; the detector's speech does.
        var detector = new FakeVoiceActivityDetector();
        await using var app = await StartAsync(services => services
            .AddSingleton<Sharplight.Audio.IVoiceActivityDetector>(detector)
            .AddSharplightSpeechRecognizer(new FakeSpeechRecognizer(), "whisper-1", m => m.LiveTranscriptionQueueTimeout = TimeSpan.Zero));
        using var socket = await ConversationSocket.ConnectWithHeadersAsync(app.GetTestServer(), "/v1/realtime?intent=transcription&update_interval=30&agreement_passes=1", [],
            "realtime");
        await socket.ReceiveUntilAsync("session.created");

        // 24 kHz: 0.5 s noise, 1 s tone, 1 s noise.
        float[] audio = [.. Noise(12000), .. Tone(24000), .. Noise(24000)];
        for (int offset = 0; offset < audio.Length; offset += 4800)
        {
            await socket.SendEventAsync(Append(audio[offset..Math.Min(audio.Length, offset + 4800)]));
        }

        var completed = (await socket.ReceiveUntilAsync("conversation.item.input_audio_transcription.completed"))!.Value;
        Assert.Equal("Hello world.", completed.GetProperty("transcript").GetString());
        var started = Assert.Single(socket.OfType("input_audio_buffer.speech_started"));
        // The tone at 500 ms less the 300 ms prefix padding (a detector frame is 32 ms; the energy rule would start at 0 on the noise).
        Assert.InRange(started.GetProperty("audio_start_ms").GetInt32(), 160, 240);
        var stopped = Assert.Single(socket.OfType("input_audio_buffer.speech_stopped"));
        Assert.InRange(stopped.GetProperty("audio_end_ms").GetInt32(), 1960, 2080);   // 500 ms after the tone ended at 1,500 ms, though the noise goes on
        Assert.True(detector.Calls > 0);

        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
        Assert.Single(socket.OfType("conversation.item.input_audio_transcription.completed"));
        Assert.Empty(socket.OfType("error"));
    }

    [Fact]
    public async Task ServerVad_UsesTheRecognizersAttachedDetector_AndKeepsTheHeldBackAudioAtTheEnd()
    {
        // WithVoiceActivityDetector: the bound recognizer's own detector, none in the container.
        var detector = new FakeVoiceActivityDetector();
        var recognizer = new FakeSpeechRecognizer();
        await using var app = await StartAsync(services => services.AddSharplightSpeechRecognizer(recognizer.WithVoiceActivityDetector(detector), "whisper-1",
            m => m.LiveTranscriptionQueueTimeout = TimeSpan.Zero));
        using var socket = await ConversationSocket.ConnectWithHeadersAsync(app.GetTestServer(),
            "/v1/realtime?intent=transcription&model=whisper-1&update_interval=30&agreement_passes=1", [], "realtime");
        await socket.ReceiveUntilAsync("session.created");

        // 0.5 s noise, then a tone of 1.03 s up to the end of the input: the last part of the tone never fills a detector chunk and reaches the turn at the end.
        float[] audio = [.. Noise(12000), .. Tone(24720)];
        for (int offset = 0; offset < audio.Length; offset += 4800)
        {
            await socket.SendEventAsync(Append(audio[offset..Math.Min(audio.Length, offset + 4800)]));
        }

        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
        var started = Assert.Single(socket.OfType("input_audio_buffer.speech_started"));
        Assert.InRange(started.GetProperty("audio_start_ms").GetInt32(), 160, 240);
        Assert.Empty(socket.OfType("input_audio_buffer.speech_stopped"));
        var completed = Assert.Single(socket.OfType("conversation.item.input_audio_transcription.completed"));
        // From the start (with its prefix) to the end of the input at 1,530 ms.
        double seconds = 1.53 - (started.GetProperty("audio_start_ms").GetInt32() / 1000.0);
        Assert.Equal(seconds, completed.GetProperty("usage").GetProperty("seconds").GetDouble(), 0.002);
        Assert.True(detector.Calls > 0);
        Assert.Empty(socket.OfType("error"));
    }

    [Fact]
    public async Task ServerVad_UsesTheAttachedDetector_OfARecognizerBoundAtTheFirstAudio()
    {
        // #1786: without ?model= the recognizer is bound when the turn detector is created, so its attached detector counts too.
        var detector = new FakeVoiceActivityDetector();
        await using var app = await StartAsync(services => services.AddSharplightSpeechRecognizer(new FakeSpeechRecognizer().WithVoiceActivityDetector(detector), "whisper-1",
            m => m.LiveTranscriptionQueueTimeout = TimeSpan.Zero));
        using var socket = await ConversationSocket.ConnectWithHeadersAsync(app.GetTestServer(), "/v1/realtime?intent=transcription&update_interval=30&agreement_passes=1", [],
            "realtime");
        await socket.ReceiveUntilAsync("session.created");

        float[] audio = [.. Noise(12000), .. Tone(24000), .. Noise(24000)];
        for (int offset = 0; offset < audio.Length; offset += 4800)
        {
            await socket.SendEventAsync(Append(audio[offset..Math.Min(audio.Length, offset + 4800)]));
        }

        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
        var started = Assert.Single(socket.OfType("input_audio_buffer.speech_started"));
        Assert.InRange(started.GetProperty("audio_start_ms").GetInt32(), 160, 240);
        Assert.True(detector.Calls > 0);
        Assert.Empty(socket.OfType("error"));
    }

    [Fact]
    public async Task BetaClients_GetTheBetaSessionEventsAndG711()
    {
        using var socket = await ConnectAsync("?intent=transcription", ("OpenAI-Beta", "realtime=v1"));
        var created = (await socket.ReceiveUntilAsync("transcription_session.created"))!.Value.GetProperty("session");
        Assert.Equal("pcm16", created.GetProperty("input_audio_format").GetString());

        await socket.SendEventAsync("""
            {"type":"transcription_session.update","session":{"input_audio_format":"g711_ulaw","input_audio_transcription":{"model":"whisper-1"},
             "turn_detection":{"type":"server_vad","silence_duration_ms":200}}}
            """);
        var updated = (await socket.ReceiveUntilAsync("transcription_session.updated"))!.Value.GetProperty("session");
        Assert.Equal("g711_ulaw", updated.GetProperty("input_audio_format").GetString());
        Assert.Equal(200, updated.GetProperty("turn_detection").GetProperty("silence_duration_ms").GetInt32());
        Assert.Equal(8000, updated.GetProperty("sharplight").GetProperty("input_sample_rate").GetInt32());

        await socket.SendEventAsync("""{"type":"transcription_session.update","session":{"turn_detection":{"type":"vad"}}}""");
        Assert.Contains("vad", (await socket.ReceiveUntilAsync("error"))!.Value.GetProperty("error").GetProperty("message").GetString());

        // mu-law: 0xFF is silence; 0x80 / 0x00 alternate the extremes (a loud square wave).
        byte[] ulaw = [.. Enumerable.Repeat((byte)0xFF, 800), .. Enumerable.Range(0, 8000).Select(i => (byte)(i % 2 == 0 ? 0x80 : 0x00)), .. Enumerable.Repeat((byte)0xFF, 4000)];
        await socket.SendBinaryAsync(ulaw);
        var completed = (await socket.ReceiveUntilAsync("conversation.item.input_audio_transcription.completed"))!.Value;
        Assert.Equal("Hello world.", completed.GetProperty("transcript").GetString());

        await socket.SendEventAsync("""{"type":"transcription_session.update","session":{"input_audio_format":"pcm16"}}""");
        Assert.Contains("format", (await socket.ReceiveUntilAsync("error"))!.Value.GetProperty("error").GetProperty("message").GetString());
    }

    [Fact]
    public async Task OtherIntentsUnknownModelsAndPlainGets_AreRefused()
    {
        using var get = await _client.GetAsync("/v1/realtime", Ct);
        Assert.Equal(HttpStatusCode.BadRequest, get.StatusCode);

        var intent = await Assert.ThrowsAnyAsync<Exception>(() => ConnectAsync("?intent=conversation"));
        Assert.Contains("400", intent.Message);

        using (var busy = await ConnectAsync("?model=whisper-1"))
        {
            await busy.ReceiveUntilAsync("session.created");
            var second = await Assert.ThrowsAnyAsync<Exception>(() => ConnectAsync("?model=whisper-1"));
            Assert.Contains("429", second.Message);
        }

        using var conversation = await ConnectAsync("");
        await conversation.SendEventAsync("""{"type":"session.update","session":{"type":"realtime"}}""");
        Assert.Contains("transcription", (await conversation.ReceiveUntilAsync("error"))!.Value.GetProperty("error").GetProperty("message").GetString());
    }

    [Fact]
    public void G711_DecodesToLinearPcm()
    {
        Assert.Equal(0, PcmDecoder.Mulaw(0xFF));
        Assert.Equal(-32124, PcmDecoder.Mulaw(0x00));
        Assert.Equal(32124, PcmDecoder.Mulaw(0x80));
        Assert.Equal(8, PcmDecoder.Alaw(0xD5));
        Assert.Equal(-8, PcmDecoder.Alaw(0x55));
        Assert.Equal(32256, PcmDecoder.Alaw(0xAA));
    }
}
