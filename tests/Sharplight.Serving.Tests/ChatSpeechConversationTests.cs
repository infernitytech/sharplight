using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Audio;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A chat model that hears recordings and speaks in its own voice as a turn-based spoken conversation (#1193, <see cref="ChatSpeechConversation"/>: Qwen2.5-Omni):
/// the conversation over the fake engine, and <c>/v1/audio/conversation</c> served by a hosted chat model.
/// </summary>
public sealed class ChatSpeechConversationTests : IAsyncLifetime
{
    private const int Width = 4;

    private readonly FakeChatSpeechOutput _voice = new();
    private readonly FakeChatAudioEncoder _tower = new(Width);
    private FakeBatchDecoder _decoder = null!;
    private SequentialEngine _engine = null!;
    private ModelService _service = null!;
    private SequentialEngine _plainEngine = null!;
    private ModelHost _host = null!;
    private WebApplication _app = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public async ValueTask InitializeAsync()
    {
        _decoder = new FakeBatchDecoder(2) { HiddenSize = Width, EmbeddingWidth = Width };
        _decoder.Script("hello");
        var tokenizer = new FakeTokenizer();
        _engine = new SequentialEngine([_decoder], tokenizer, new ChatModelOptions());
        var audio = new AudioPrompts(_tower, tokenizer, ownsEncoder: true, FakeChatAudioEncoder.Layout);
        _service = new ModelService(_engine, ApiHost.Template, new ModelServiceOptions { ModelName = "omni", DefaultMaxTokens = 64, SpeechOutput = _voice }, audio: audio);

        // A chat model without audio input: no conversation.
        _plainEngine = T.Sequential(new FakeBatchDecoder(1));
        var plain = new ModelService(_plainEngine, ApiHost.Template, new ModelServiceOptions { ModelName = "plain", SpeechOutput = new FakeChatSpeechOutput() });

        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        _host.Adopt("omni", _service);
        _host.Adopt("plain", plain);
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(_host, o => o.ServeHostModels = true);
        builder.Services.AddSingleton(new AudioApiOptions { ConversationQueueTimeout = TimeSpan.Zero });
        _app = builder.Build();
        _app.UseWebSockets();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync(Ct);
    }

    public async ValueTask DisposeAsync()
    {
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
        _engine.Dispose();
        _plainEngine.Dispose();
    }

    private static byte[] Wav(int samples, int rate)
    {
        var wav = new MemoryStream();
        WavFile.Write(wav, new AudioBuffer(Enumerable.Range(0, samples).Select(i => MathF.Sin(i * 0.01f) * 0.5f).ToArray(), rate));
        return wav.ToArray();
    }

    private async Task<HttpResponseMessage> PostAsync(params (string Name, string Value)[] fields)
    {
        using var client = _app.GetTestServer().CreateClient();
        using var form = new MultipartFormDataContent { { new ByteArrayContent(Wav(8000, 16000)), "file", "talk.wav" } };
        foreach (var (name, value) in fields)
        {
            form.Add(new StringContent(value), name);
        }

        return await client.PostAsync("/v1/audio/conversation", form, Ct);
    }

    [Fact]
    public void Supports_needs_audio_input_and_a_voice_of_its_own()
    {
        Assert.True(ChatSpeechConversation.Supports(_service));
        Assert.Same(ChatSpeechConversation.For(_service), ChatSpeechConversation.For(_service));
        using var engine = T.Sequential(new FakeBatchDecoder(1));
        var mute = new ModelService(engine, ApiHost.Template, new ModelServiceOptions { ModelName = "mute" }, audio: new AudioPrompts(new FakeChatAudioEncoder(Width), new FakeTokenizer(), true, FakeChatAudioEncoder.Layout));
        Assert.False(ChatSpeechConversation.Supports(mute));
        Assert.Throws<NotSupportedException>(() => ChatSpeechConversation.For(mute));
    }

    [Fact]
    public async Task Streaming_starts_after_the_input_with_times_from_its_end()
    {
        var conversation = ChatSpeechConversation.For(_service);
        Assert.Equal(FakeChatSpeechOutput.Rate, conversation.SampleRate);
        var updates = new List<SpeechConversationUpdate>();
        await foreach (var update in conversation.RespondStreamingAsync(Chunks(), new SpeechConversationOptions { Voice = "warm" }, Ct))
        {
            updates.Add(update);
        }

        // The user's 0.5 s (two buffers, the second at 8 kHz) were heard as one recording at the tower's rate.
        Assert.Equal(8000, _tower.Encoded[^1]);
        Assert.Equal(5, updates.Count);   // one 10-sample chunk per answer token
        Assert.Equal("hello", string.Concat(updates.SelectMany(u => u.Words).Select(w => w.Text)));
        Assert.All(updates[0].Words, word => Assert.Equal(TimeSpan.FromSeconds(0.5), word.Time));
        Assert.Equal(TimeSpan.FromSeconds(0.5), updates[0].Time);
        Assert.Equal(TimeSpan.FromSeconds(0.5) + TimeSpan.FromSeconds(40.0 / FakeChatSpeechOutput.Rate), updates[^1].Time);
        Assert.Equal("warm", _voice.Answers[^1].Voice);
        Assert.Equal((int)'h' / 256f, updates[0].Audio.Samples.Span[0], 5);

        static async IAsyncEnumerable<AudioBuffer> Chunks()
        {
            await Task.Yield();
            yield return new AudioBuffer(new float[4000], 16000);
            yield return new AudioBuffer(new float[2000], 8000);
        }
    }

    [Fact]
    public async Task Streaming_voice_yields_audio_before_the_text_ends()
    {
        // A voice that speaks while the text is generated (#1194, Qwen2.5-Omni's talker): its first chunk goes out before the answer's text ends (#1372).
        var voice = new FakeChatSpeechOutput { StreamingChunk = 1 };
        var decoder = new FakeBatchDecoder(1) { HiddenSize = Width, EmbeddingWidth = Width };
        decoder.Script("hello");
        var script = decoder.Next;
        using var gate = new ManualResetEventSlim();
        int held = 0;
        decoder.Next = ctx =>
        {
            // The engine holds the answer after "hel" until the test has the first update.
            if (Generated(ctx) >= 3 && !gate.IsSet)
            {
                Interlocked.Exchange(ref held, 1);
                Assert.True(gate.Wait(TimeSpan.FromSeconds(30)), "The conversation yielded no audio while the text was generated.");
            }

            return script(ctx);
        };
        var tokenizer = new FakeTokenizer();
        using var engine = new SequentialEngine([decoder], tokenizer, new ChatModelOptions());
        var audio = new AudioPrompts(new FakeChatAudioEncoder(Width), tokenizer, ownsEncoder: true, FakeChatAudioEncoder.Layout);
        var service = new ModelService(engine, ApiHost.Template, new ModelServiceOptions { ModelName = "omni-streaming", DefaultMaxTokens = 64, SpeechOutput = voice }, audio: audio);
        using var conversation = new ChatSpeechConversation(service);

        var updates = new List<SpeechConversationUpdate>();
        await foreach (var update in conversation.RespondStreamingAsync(Input(), cancellationToken: Ct))
        {
            if (updates.Count == 0)
            {
                Assert.False(gate.IsSet);
                // The text is not complete yet: the decoder stops after "hel" until the gate opens (the first chunk can arrive before it gets there).
                Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref held) == 1, TimeSpan.FromSeconds(30)));
                Assert.Equal(TimeSpan.FromSeconds(0.25), update.Time);
                Assert.NotEmpty(update.Audio.Samples.ToArray());
                Assert.All(update.Words, word => Assert.Equal(TimeSpan.FromSeconds(0.25), word.Time));
                gate.Set();
            }

            updates.Add(update);
        }

        Assert.True(gate.IsSet);
        Assert.Equal("hello", string.Concat(updates.SelectMany(u => u.Words).Select(w => w.Text)));
        Assert.Equal(50, updates.Sum(u => u.Audio.FrameCount));
        for (int i = 1; i < updates.Count; i++)
        {
            Assert.True(updates[i].Time >= updates[i - 1].Time);
            Assert.All(updates[i].Words, word => Assert.Equal(updates[i].Time, word.Time));
        }

        static int Generated(IReadOnlyList<int> ctx)
        {
            for (int i = ctx.Count - 1; i >= 0; i--)
            {
                if (ctx[i] == FakeBatchDecoder.Marker)
                {
                    return ctx.Count - i - 1;
                }
            }

            return 0;
        }

        static async IAsyncEnumerable<AudioBuffer> Input()
        {
            await Task.Yield();
            yield return new AudioBuffer(new float[4000], 16000);
        }
    }

    [Fact]
    public async Task Post_to_a_hosted_chat_model_returns_the_reply_after_the_input()
    {
        using var response = await PostAsync(("model", "omni"), ("voice", "warm"));
        string body = await response.Content.ReadAsStringAsync(Ct);
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        using var json = JsonDocument.Parse(body);
        var root = json.RootElement;
        Assert.Equal("hello", root.GetProperty("text").GetString());
        Assert.Equal(FakeChatSpeechOutput.Rate, root.GetProperty("sample_rate").GetInt32());
        Assert.Equal(0.5 + (50.0 / FakeChatSpeechOutput.Rate), root.GetProperty("duration").GetDouble(), 4);   // the input's silence, then 5 chunks of 10
        Assert.Equal(0.5, root.GetProperty("words")[0].GetProperty("start").GetDouble(), 3);
        var audio = WavFile.Read(new MemoryStream(root.GetProperty("audio").GetBytesFromBase64()));
        Assert.Equal(8050, audio.FrameCount);
        Assert.Equal(0f, audio.Samples.Span[7999]);
        Assert.NotEqual(0f, audio.Samples.Span[8000]);
        Assert.Equal("warm", _voice.Answers[^1].Voice);

        using var voice = await PostAsync(("model", "omni"), ("voice", "nobody"));
        Assert.Equal(HttpStatusCode.BadRequest, voice.StatusCode);
        using var plain = await PostAsync(("model", "plain"));
        Assert.Equal(HttpStatusCode.NotFound, plain.StatusCode);
        Assert.Contains("cannot hold a spoken conversation", await plain.Content.ReadAsStringAsync(Ct), StringComparison.Ordinal);
    }

    [Fact]
    public async Task WebSocket_answers_when_the_input_ends()
    {
        using var socket = await ConversationSocket.ConnectAsync(_app.GetTestServer(), "?model=omni&input_sample_rate=16000&output_audio_format=float32");
        var session = (await socket.ReceiveUntilAsync("session.created"))!.Value.GetProperty("session");
        Assert.Equal(FakeChatSpeechOutput.Rate, session.GetProperty("sample_rate").GetInt32());
        await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[4800]));
        await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[3200]));
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();

        Assert.Equal(8000, _tower.Encoded[^1]);
        Assert.Equal("hello", string.Concat(socket.OfType("response.audio_transcript.delta").Select(e => e.GetProperty("delta").GetString())));
        int samples = socket.OfType("response.audio.delta").Sum(e => e.GetProperty("delta").GetBytesFromBase64().Length / 4);
        Assert.Equal(50, samples);
        Assert.Single(socket.OfType("response.done"));
    }
}
