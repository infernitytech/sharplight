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

/// <summary><c>/v1/audio/conversation</c> (a recording by POST, a live conversation over a WebSocket) over fake conversation models: registered, and on a model host.</summary>
public sealed class AudioConversationApiTests : IAsyncLifetime
{
    private readonly FakeSpeechConversation _registered = new("moshi");
    private readonly FakeSpeechConversation _slotA = new("hosted");
    private readonly FakeSpeechConversation _slotB = new("hosted");
    private readonly RecordingUsageObserver _usage = new();
    private WebApplication _app = null!;
    private WebApplication _hostApp = null!;
    private ModelHost _host = null!;
    private HttpClient _client = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public async ValueTask InitializeAsync()
    {
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightSpeechConversation(_registered, configure: m => m.ConversationQueueTimeout = TimeSpan.Zero);
        _app = builder.Build();
        _app.UseWebSockets();
        _app.MapSharplightAudio();
        await _app.StartAsync(Ct);
        _client = _app.GetTestClient();

        // A host with a two-slot speech-to-speech model, served through the full server pipeline.
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        _host.Register(new ModelRegistration
        {
            Name = "s2s",
            Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new TaskClientInstance([_slotA, _slotB], 0, HostedModelKind.TaskModel, ownsClients: false)),
        });
        var hostBuilder = WebApplication.CreateBuilder();
        hostBuilder.WebHost.UseTestServer();
        hostBuilder.Logging.ClearProviders();
        hostBuilder.Services.AddSharplightServer(_host, o => o.ServeHostModels = true);
        hostBuilder.Services.AddSingleton(new AudioApiOptions { ConversationQueueTimeout = TimeSpan.Zero });
        hostBuilder.Services.AddSingleton<IUsageObserver>(_usage);
        _hostApp = hostBuilder.Build();
        _hostApp.UseSharplightServer();
        _hostApp.MapSharplightServer();
        await _hostApp.StartAsync(Ct);
    }

    public async ValueTask DisposeAsync()
    {
        _client.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        await _hostApp.StopAsync();
        await _hostApp.DisposeAsync();
        _host.Dispose();
    }

    private static byte[] Wav(int samples, int rate)
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(Enumerable.Range(0, samples).Select(i => MathF.Sin(i * 0.01f) * 0.5f).ToArray(), rate));
        return wav.ToArray();
    }

    private static async Task<HttpResponseMessage> PostAsync(HttpClient client, params (string Name, string Value)[] fields)
    {
        using var form = new MultipartFormDataContent { { new ByteArrayContent(Wav(12000, 12000)), "file", "talk.wav" } };
        foreach (var (name, value) in fields)
        {
            form.Add(new StringContent(value), name);
        }

        return await client.PostAsync("/v1/audio/conversation", form, Ct);
    }

    [Fact]
    public async Task Post_ReturnsTextWordsAndTheReplyAsWav()
    {
        using var response = await PostAsync(_client, ("model", "moshi"), ("listen_after", "0.5"), ("seed", "7"), ("temperature", "0"));
        string body = await response.Content.ReadAsStringAsync(Ct);
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        using var json = JsonDocument.Parse(body);
        var root = json.RootElement;
        Assert.Equal("Hi there", root.GetProperty("text").GetString());
        Assert.Equal(2, root.GetProperty("words").GetArrayLength());
        Assert.Equal(0.08, root.GetProperty("words")[1].GetProperty("start").GetDouble(), 3);
        Assert.Equal(24000, root.GetProperty("sample_rate").GetInt32());
        Assert.Equal(1.5, root.GetProperty("duration").GetDouble(), 3);   // 1 s of input (resampled to 24 kHz) + 0.5 s of listening
        var audio = WavFile.Read(new MemoryStream(root.GetProperty("audio").GetBytesFromBase64()));
        Assert.Equal(36000, audio.FrameCount);
        Assert.Equal(24000, _registered.ReceivedSamples);
        Assert.Equal(TimeSpan.FromSeconds(0.5), _registered.LastOptions!.ListenAfter);
        Assert.Equal(0f, _registered.LastOptions.AudioSampling.Temperature);
        Assert.Equal(7, _registered.LastOptions.AudioSampling.Seed);
        Assert.Equal(7, _registered.LastOptions.TextSampling.Seed);
        Assert.Equal(new Sharplight.Llm.SamplingOptions { Seed = 7 }, _registered.LastOptions.TextSampling);   // unset: the model's own sampling
    }

    [Fact]
    public async Task Post_WavFormatAndErrors()
    {
        using var wav = await PostAsync(_client, ("response_format", "wav"), ("listen_after", "0"));
        Assert.Equal(HttpStatusCode.OK, wav.StatusCode);
        Assert.Equal("audio/wav", wav.Content.Headers.ContentType!.MediaType);
        Assert.Equal(24000, WavFile.Read(new MemoryStream(await wav.Content.ReadAsByteArrayAsync(Ct))).FrameCount);

        using var format = await PostAsync(_client, ("response_format", "mp3"));
        Assert.Equal(HttpStatusCode.BadRequest, format.StatusCode);
        using var listen = await PostAsync(_client, ("listen_after", "-1"));
        Assert.Equal(HttpStatusCode.BadRequest, listen.StatusCode);
        using var noFile = await _client.PostAsync("/v1/audio/conversation", new MultipartFormDataContent { { new StringContent("moshi"), "model" } }, Ct);
        Assert.Equal(HttpStatusCode.BadRequest, noFile.StatusCode);
        using var plainGet = await _client.GetAsync("/v1/audio/conversation", Ct);
        Assert.Equal(HttpStatusCode.BadRequest, plainGet.StatusCode);
    }

    [Fact]
    public async Task WebSocket_StreamsAudioAndTranscriptEvents()
    {
        using var socket = await ConversationSocket.ConnectAsync(_app.GetTestServer(), "?listen_after=0.16&chunk_frames=1", protocols: ["sharplight-realtime"]);
        Assert.Equal("sharplight-realtime", socket.Socket.SubProtocol);
        var created = await socket.ReceiveUntilAsync("session.created");
        Assert.Equal(24000, created!.Value.GetProperty("session").GetProperty("sample_rate").GetInt32());
        Assert.Equal(1920, created.Value.GetProperty("session").GetProperty("frame_samples").GetInt32());

        // Two frames of 24 kHz input: split mid-sample across binary messages, plus a base64 append event.
        var samples = Enumerable.Range(0, 3840).Select(i => (i % 100) / 200f).ToArray();
        var pcm = ConversationSocket.Pcm16(samples);
        await socket.SendBinaryAsync(pcm[..1001]);
        await socket.SendBinaryAsync(pcm[1001..3840]);
        await socket.SendEventAsync($$"""{"type":"input_audio_buffer.append","audio":"{{Convert.ToBase64String(pcm[3840..])}}"}""");
        await socket.SendEventAsync("""{"type":"session.update"}""");
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();

        Assert.Equal(WebSocketCloseStatusOf(socket), System.Net.WebSockets.WebSocketCloseStatus.NormalClosure);
        Assert.Equal(3840, _registered.ReceivedSamples);
        Assert.Equal(1, _registered.LastOptions!.ChunkFrames);
        var deltas = socket.OfType("response.audio.delta").ToList();
        Assert.Equal(4, deltas.Count);   // 2 frames of input + 2 frames (0.16 s) of listening
        var first = deltas[0].GetProperty("delta").GetBytesFromBase64();
        Assert.Equal(3840, first.Length);
        Assert.Equal((short)Math.Round(samples[1] / 2 * short.MaxValue), BitConverter.ToInt16(first, 2));
        Assert.Equal(0.08, deltas[1].GetProperty("time").GetDouble(), 3);
        Assert.Equal(["Hi", " there"], socket.OfType("response.audio_transcript.delta").Select(e => e.GetProperty("delta").GetString()!));
        var unknown = Assert.Single(socket.OfType("error"));
        Assert.Equal("unknown_event", unknown.GetProperty("error").GetProperty("code").GetString());
        var done = Assert.Single(socket.OfType("response.done"));
        Assert.Equal("Hi there", done.GetProperty("text").GetString());
        Assert.Equal(0.32, done.GetProperty("duration").GetDouble(), 3);
    }

    private static System.Net.WebSockets.WebSocketCloseStatus? WebSocketCloseStatusOf(ConversationSocket socket) => socket.Socket.CloseStatus;

    [Fact]
    public async Task WebSocket_BinaryFloatOutputAndResampledInput()
    {
        using var socket = await ConversationSocket.ConnectAsync(_app.GetTestServer(),
            "?listen_after=0&chunk_frames=2&input_sample_rate=12000&input_audio_format=float32&output_audio_format=float32&binary_audio=true");
        var input = Enumerable.Range(0, 1920).Select(i => 0.25f).ToArray();
        var bytes = new byte[input.Length * 4];
        Buffer.BlockCopy(input, 0, bytes, 0, bytes.Length);
        await socket.SendBinaryAsync(bytes);
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();

        Assert.Equal(3840, _registered.ReceivedSamples);   // 1920 samples at 12 kHz → 3840 at 24 kHz
        Assert.Empty(socket.OfType("response.audio.delta"));
        var chunk = Assert.Single(socket.Binary);
        Assert.Equal(3840 * 4, chunk.Length);
        Assert.Equal(0.125f, BitConverter.ToSingle(chunk, 2000 * 4), 3);
        Assert.Single(socket.OfType("response.done"));
    }

    [Fact]
    public async Task OneConversationPerClient_TheNextRequestIsRefusedWhileItRuns()
    {
        _registered.Hold = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var socket = await ConversationSocket.ConnectAsync(_app.GetTestServer(), "?chunk_frames=1&listen_after=0");
        await socket.ReceiveUntilAsync("session.created");
        await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[1920]));
        await socket.ReceiveUntilAsync("response.audio.delta");

        using var busy = await PostAsync(_client);
        Assert.Equal(HttpStatusCode.TooManyRequests, busy.StatusCode);
        Assert.Contains("model_busy", await busy.Content.ReadAsStringAsync(Ct));
        Assert.NotNull(busy.Headers.RetryAfter);

        _registered.Hold.SetResult();
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();
        _registered.Hold = null;

        // The socket closes before the handler returns the client to the pool, so the next request may briefly still see it taken.
        var free = await PostAsync(_client, ("listen_after", "0"));
        for (int attempt = 0; free.StatusCode == HttpStatusCode.TooManyRequests && attempt < 50; attempt++)
        {
            free.Dispose();
            await Task.Delay(20, Ct);
            free = await PostAsync(_client, ("listen_after", "0"));
        }

        using (free)
        {
            Assert.Equal(HttpStatusCode.OK, free.StatusCode);
        }
    }

    [Fact]
    public async Task ClientCloseAbandonsTheConversationAndFreesTheClient()
    {
        using (var socket = await ConversationSocket.ConnectAsync(_app.GetTestServer(), "?chunk_frames=1"))
        {
            await socket.ReceiveUntilAsync("session.created");
            await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[1920]));
            await socket.ReceiveUntilAsync("response.audio.delta");
            await socket.Socket.CloseOutputAsync(System.Net.WebSockets.WebSocketCloseStatus.NormalClosure, "bye", Ct);
            await socket.DrainAsync();
        }

        // The slot comes back once the server has wound the conversation down.
        HttpStatusCode status = HttpStatusCode.TooManyRequests;
        for (int i = 0; i < 50 && status == HttpStatusCode.TooManyRequests; i++)
        {
            using var response = await PostAsync(_client, ("listen_after", "0"));
            status = response.StatusCode;
            if (status == HttpStatusCode.TooManyRequests)
            {
                await Task.Delay(50, Ct);
            }
        }

        Assert.Equal(HttpStatusCode.OK, status);
    }

    [Fact]
    public async Task HostedModel_RunsOneConversationPerSlot()
    {
        _slotA.Hold = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _slotB.Hold = _slotA.Hold;
        var server = _hostApp.GetTestServer();
        using var first = await ConversationSocket.ConnectAsync(server, "?model=s2s&chunk_frames=1&listen_after=0");
        using var second = await ConversationSocket.ConnectAsync(server, "?model=s2s&chunk_frames=1&listen_after=0");
        foreach (var socket in new[] { first, second })
        {
            Assert.Equal("s2s", (await socket.ReceiveUntilAsync("session.created"))!.Value.GetProperty("session").GetProperty("model").GetString());
            await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[1920]));
            await socket.ReceiveUntilAsync("response.audio.delta");
        }

        await Task.WhenAll(_slotA.Started.Task, _slotB.Started.Task).WaitAsync(TimeSpan.FromSeconds(10), Ct);
        using var client = server.CreateClient();
        using var busy = await PostAsync(client, ("model", "s2s"));
        Assert.Equal(HttpStatusCode.TooManyRequests, busy.StatusCode);

        _slotA.Hold.SetResult();
        foreach (var socket in new[] { first, second })
        {
            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
            Assert.Single(socket.OfType("response.done"));
        }

        _slotA.Hold = _slotB.Hold = null;
        using var ok = await PostAsync(client, ("model", "s2s"), ("listen_after", "0"));
        Assert.Equal(HttpStatusCode.OK, ok.StatusCode);
        using var unknown = await PostAsync(client, ("model", "nope"));
        Assert.Equal(HttpStatusCode.NotFound, unknown.StatusCode);
    }

    [Fact]
    public async Task Usage_CountsTheInputAndOutputAudioSeconds_TheWebSocketAtItsEndWithStatus200()
    {
        var server = _hostApp.GetTestServer();
        using (var client = server.CreateClient())
        {
            // 1 s of input (12,000 samples at 12 kHz), a reply of 1 s + 0.5 s of listening.
            using var posted = await PostAsync(client, ("model", "s2s"), ("listen_after", "0.5"));
            Assert.Equal(HttpStatusCode.OK, posted.StatusCode);
        }

        var post = await UsageOfAsync(usage => usage.Api == SharplightApiNames.AudioConversation && !usage.Streaming);
        Assert.Equal((1.0, 1.5, 200, 0L, 0L), (Math.Round(post.InputAudioSeconds, 3), Math.Round(post.OutputAudioSeconds, 3), post.StatusCode, post.InputTokens, post.OutputTokens));

        // Two frames (0.16 s at 24 kHz) in, two frames of reply plus two of listening (0.32 s) out, reported when the socket ends; the upgrade's 101 reports 200.
        using (var socket = await ConversationSocket.ConnectAsync(server, "?model=s2s&chunk_frames=1&listen_after=0.16"))
        {
            await socket.ReceiveUntilAsync("session.created");
            await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[3840]));
            await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
            await socket.DrainAsync();
        }

        var live = await UsageOfAsync(usage => usage.Api == SharplightApiNames.AudioConversation && usage.Streaming);
        Assert.Equal((0.16, 0.32, 200), (Math.Round(live.InputAudioSeconds, 3), Math.Round(live.OutputAudioSeconds, 3), live.StatusCode));
        Assert.Equal("s2s", live.Model);
    }

    // The pipeline reports after the handler returned, which can be after the client saw the response or the close.
    private async Task<SharplightUsage> UsageOfAsync(Func<SharplightUsage, bool> match)
    {
        for (int i = 0; i < 500; i++)
        {
            if (_usage.Usages.Where(match).ToList() is [var usage])
            {
                return usage;
            }

            await Task.Delay(10, Ct);
        }

        return Assert.Single(_usage.Usages, usage => match(usage));
    }
}
