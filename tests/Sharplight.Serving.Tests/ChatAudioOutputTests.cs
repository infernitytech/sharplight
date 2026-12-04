using System.Net;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.AspNetCore;

namespace Sharplight.Serving.Tests;

/// <summary>Spoken chat answers (#998): <c>modalities: ["text", "audio"]</c> on <c>/v1/chat/completions</c>, spoken by a registered synthesizer.</summary>
public sealed class ChatAudioOutputTests
{
    private const string Answer = "Hello there. This is a **spoken** answer! And `code` too.";

    private static Task<ApiHost> Create(FakeSpeechSynthesizer synthesizer, Action<SharplightServerOptions>? configure = null, string? name = null)
        => ApiHost.Create(configure, services: s => s.AddSharplightSpeechSynthesizer(synthesizer, name));

    private static string Request(string extra) => """{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0""" + extra + "}";

    [Fact]
    public async Task NonStreaming_answer_carries_wav_audio_and_its_transcript()
    {
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await Create(synthesizer);
        h.Decoder.Script(Answer);
        var (status, body) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"],"audio":{"voice":"echo","format":"wav"}"""));
        Assert.Equal(HttpStatusCode.OK, status);
        var message = body.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal(JsonValueKind.Null, message.GetProperty("content").ValueKind);
        var audio = message.GetProperty("audio");
        Assert.StartsWith("audio_", audio.GetProperty("id").GetString());
        Assert.Equal(Answer, audio.GetProperty("transcript").GetString());
        Assert.Equal("wav", audio.GetProperty("format").GetString());
        Assert.Equal(8000, audio.GetProperty("sample_rate").GetInt32());
        Assert.True(audio.GetProperty("expires_at").GetInt64() > DateTimeOffset.UtcNow.ToUnixTimeSeconds());
        byte[] wav = Convert.FromBase64String(audio.GetProperty("data").GetString()!);
        var decoded = Audio.WavFile.Read(new MemoryStream(wav));
        Assert.Equal(8000, decoded.SampleRate);
        Assert.Equal("Hello there. This is a spoken answer! And code too.", synthesizer.LastText);   // markup is not spoken
        Assert.Equal(100 * 10, decoded.Samples.Length);
        Assert.Equal("echo", synthesizer.LastOptions!.Voice);
    }

    [Fact]
    public async Task NonStreaming_pcm16_is_raw_samples()
    {
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await Create(synthesizer);
        h.Decoder.Script("One two three.");
        var (status, body) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["audio","text"],"audio":{"format":"pcm16"}"""));
        Assert.Equal(HttpStatusCode.OK, status);
        var audio = body.GetProperty("choices")[0].GetProperty("message").GetProperty("audio");
        Assert.Equal("pcm16", audio.GetProperty("format").GetString());
        Assert.Equal(3 * 100 * 2, Convert.FromBase64String(audio.GetProperty("data").GetString()!).Length);
        Assert.Null(synthesizer.LastOptions!.Voice);
    }

    [Fact]
    public async Task Text_only_requests_are_unchanged()
    {
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await Create(synthesizer);
        h.Decoder.Script("Plain.");
        var (status, body) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text"]"""));
        Assert.Equal(HttpStatusCode.OK, status);
        var message = body.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("Plain.", message.GetProperty("content").GetString());
        Assert.False(message.TryGetProperty("audio", out _));
        Assert.Null(synthesizer.LastText);
    }

    [Fact]
    public async Task Streaming_interleaves_transcript_and_pcm_chunks_sentence_by_sentence()
    {
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await Create(synthesizer);
        h.Decoder.Script("First sentence here. Second one follows now.");
        var events = await h.PostSse("/v1/chat/completions", Request(""","stream":true,"modalities":["text","audio"]"""));
        Assert.Equal("[DONE]", events[^1].Data);
        var deltas = events[..^1].Select(e => JsonDocument.Parse(e.Data).RootElement.GetProperty("choices")[0]).ToList();
        Assert.Equal(JsonValueKind.Null, deltas[0].GetProperty("delta").GetProperty("content").ValueKind);
        var audio = deltas.Where(d => d.GetProperty("delta").TryGetProperty("audio", out _)).Select(d => d.GetProperty("delta").GetProperty("audio")).ToList();
        string transcript = string.Concat(audio.Where(a => a.TryGetProperty("transcript", out _)).Select(a => a.GetProperty("transcript").GetString()));
        Assert.Equal("First sentence here. Second one follows now.", transcript);
        var data = audio.Where(a => a.TryGetProperty("data", out _)).ToList();
        Assert.Equal(7, data.Count);   // one fake chunk per word, the two sentences spoken separately
        Assert.All(data, a => Assert.Equal(200, Convert.FromBase64String(a.GetProperty("data").GetString()!).Length));
        Assert.All(data, a => Assert.Equal(8000, a.GetProperty("sample_rate").GetInt32()));
        Assert.Single(audio.Select(a => a.GetProperty("id").GetString()).Distinct());
        Assert.Equal("Second one follows now.", synthesizer.LastText);

        // The finish comes after the last audio chunk, preceded by the audio's expiry.
        int finish = deltas.FindIndex(d => d.GetProperty("finish_reason").ValueKind == JsonValueKind.String);
        int lastData = deltas.FindLastIndex(d => d.GetProperty("delta").TryGetProperty("audio", out var a) && a.TryGetProperty("data", out _));
        Assert.True(lastData < finish);
        Assert.True(deltas[finish - 1].GetProperty("delta").GetProperty("audio").TryGetProperty("expires_at", out _));
        Assert.Equal("stop", deltas[finish].GetProperty("finish_reason").GetString());
    }

    [Fact]
    public async Task Named_model_and_server_default_pick_the_synthesizer()
    {
        using var first = new FakeSpeechSynthesizer();
        using var second = new FakeSpeechSynthesizer();
        await using var h = await ApiHost.Create(o => o.ChatSpeechModel = "voice-b", services: s => s
            .AddSharplightSpeechSynthesizer(first, "voice-a")
            .AddSharplightSpeechSynthesizer(second, "voice-b"));
        h.Decoder.Script("Hi.");
        var (status, _) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"]"""));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Null(first.LastText);
        Assert.Equal("Hi.", second.LastText);

        h.Decoder.Script("Hi.");
        (status, _) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"],"audio":{"model":"voice-a"}"""));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("Hi.", first.LastText);

        (status, var error) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"],"audio":{"model":"nope"}"""));
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Equal("audio.model", error.GetProperty("error").GetProperty("param").GetString());
    }

    [Fact]
    public async Task The_request_contexts_speech_model_overrides_the_server_default()
    {
        // #1060: a host with endpoints of their own (the enterprise server) sets the default per request, over the server-wide option.
        using var first = new FakeSpeechSynthesizer();
        using var second = new FakeSpeechSynthesizer();
        await using var h = await ApiHost.Create(o => o.ChatSpeechModel = "voice-a", services: s => s
            .AddSharplightSpeechSynthesizer(first, "voice-a")
            .AddSharplightSpeechSynthesizer(second, "voice-b"),
            endpoint: o => o.Resolver = new ScopeResolver(new SharplightRequestContext { ChatSpeechModel = "voice-b" }));
        h.Decoder.Script("Hi.");
        var (status, _) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"]"""));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Null(first.LastText);
        Assert.Equal("Hi.", second.LastText);

        // The request's own audio.model still wins.
        h.Decoder.Script("Hi.");
        (status, _) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"],"audio":{"model":"voice-a"}"""));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("Hi.", first.LastText);
    }

    [Fact]
    public async Task An_endpoint_with_audio_off_refuses_audio_output()
    {
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await ApiHost.Create(services: s => s.AddSharplightSpeechSynthesizer(synthesizer), endpoint: o => o.Audio = false);
        h.Decoder.Script("Hi.");
        var (status, error) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"]"""));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("modalities", error.GetProperty("error").GetProperty("param").GetString());
        Assert.Contains("turned off on this endpoint", error.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);
        Assert.Null(synthesizer.LastText);

        // Text answers are unaffected.
        h.Decoder.Script("Hi.");
        (status, _) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text"]"""));
        Assert.Equal(HttpStatusCode.OK, status);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task The_spoken_seconds_are_reported_as_output_audio(bool stream)
    {
        // Billed like /v1/audio/speech (#1038, #1060): the fake speaks 100 samples at 8 kHz per word, 3 words = 37.5 ms, next to the answer's tokens.
        using var synthesizer = new FakeSpeechSynthesizer();
        var usage = new RecordingUsageObserver();
        await using var h = await ApiHost.Create(services: s => s.AddSharplightSpeechSynthesizer(synthesizer), endpoint: o => o.UsageObserver = usage);
        h.Decoder.Script("One two three.");
        string request = Request(stream ? ""","stream":true,"modalities":["text","audio"]""" : ""","modalities":["text","audio"]""");
        if (stream)
        {
            Assert.Equal("[DONE]", (await h.PostSse("/v1/chat/completions", request))[^1].Data);
        }
        else
        {
            Assert.Equal(HttpStatusCode.OK, (await h.PostJson("/v1/chat/completions", request)).Status);
        }

        for (int i = 0; i < 500 && usage.Usages.Count == 0; i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        var reported = Assert.Single(usage.Usages);
        Assert.Equal((SharplightApiNames.OpenAiChatCompletions, 0.0, 0.0375, 200), (reported.Api, reported.InputAudioSeconds, Math.Round(reported.OutputAudioSeconds, 4), reported.StatusCode));
        Assert.True(reported.OutputTokens > 0);
    }

    [Fact]
    public async Task A_host_served_synthesizer_leaves_the_request_admitted_and_metered_for_its_chat_model()
    {
        // With ServeHostModels and per-request aliases (the enterprise server, #1060) the synthesizer is a host task model: leasing it must not run admission a
        // second time (one request, one rate-limit hit and concurrency slot) nor make the speech model the request's model (usage row, response name).
        using var synthesizer = new FakeSpeechSynthesizer();
        var usage = new RecordingUsageObserver();
        var admission = new ScopeAdmission("nobody");
        await using var h = await ApiHost.Create(o => o.ServeHostModels = true, endpoint: o =>
        {
            o.UsageObserver = usage;
            o.Admission = admission;
            o.Resolver = new ScopeResolver(new SharplightRequestContext
            {
                Models = new Dictionary<string, string> { ["chat"] = "fake-model", ["voice"] = "tts" },
                ChatSpeechModel = "voice",
            });
        });
        h.App.Services.GetRequiredService<SharplightServerContext>().Host.Register(new Llm.Serving.Hosting.ModelRegistration
        {
            Name = "tts",
            Loader = new FakeTaskLoader(Llm.Serving.Hosting.HostedModelKind.TaskModel, () => new FakeTaskLoaded(synthesizer)),
        });
        h.Decoder.Script("One two three.");
        var (status, body) = await h.PostJson("/v1/chat/completions", """{"model":"chat","messages":[{"role":"user","content":"hi"}],"modalities":["text","audio"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("chat", body.GetProperty("model").GetString());
        Assert.Equal("One two three.", synthesizer.LastText);
        Assert.Equal(1, admission.Admitted);

        for (int i = 0; i < 500 && usage.Usages.Count == 0; i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        var reported = Assert.Single(usage.Usages);
        Assert.Equal(("chat", 0.0375), (reported.Model, Math.Round(reported.OutputAudioSeconds, 4)));
        Assert.Equal(0, admission.Held);
    }

    [Fact]
    public async Task A_remote_synthesizer_of_the_request_context_speaks_names_the_host_does_not_serve()
    {
        // #1181: a cluster node whose speech model runs on another node hands out a synthesizer that synthesizes there; it is used for the context's
        // chat speech model (not one of the request's aliases), disposed after the response, and the request stays admitted once for its chat model.
        var created = new List<FakeSpeechSynthesizer>();
        var usage = new RecordingUsageObserver();
        var admission = new ScopeAdmission("nobody");
        await using var h = await ApiHost.Create(o => o.ServeHostModels = true, endpoint: o =>
        {
            o.UsageObserver = usage;
            o.Admission = admission;
            o.Resolver = new ScopeResolver(new SharplightRequestContext
            {
                Models = new Dictionary<string, string> { ["chat"] = "fake-model" },
                ChatSpeechModel = "voice",
                RemoteSynthesizer = name =>
                {
                    if (name != "voice")
                    {
                        return null;
                    }

                    var synthesizer = new FakeSpeechSynthesizer();
                    created.Add(synthesizer);
                    return synthesizer;
                },
            });
        });
        h.Decoder.Script("One two three.");
        var (status, body) = await h.PostJson("/v1/chat/completions", """{"model":"chat","messages":[{"role":"user","content":"hi"}],"modalities":["text","audio"]}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("chat", body.GetProperty("model").GetString());
        var used = Assert.Single(created);
        Assert.Equal("One two three.", used.LastText);
        Assert.True(used.Disposed);
        Assert.Equal(1, admission.Admitted);

        for (int i = 0; i < 500 && usage.Usages.Count == 0; i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.Equal(("chat", 0.0375), (Assert.Single(usage.Usages).Model, Math.Round(usage.Usages[0].OutputAudioSeconds, 4)));

        // A name the context does not know either is still 404.
        h.Decoder.Script("Hi.");
        (status, var error) = await h.PostJson("/v1/chat/completions", """{"model":"chat","messages":[{"role":"user","content":"hi"}],"modalities":["text","audio"],"audio":{"model":"nope"}}""");
        Assert.Equal(HttpStatusCode.NotFound, status);
        Assert.Equal("audio.model", error.GetProperty("error").GetProperty("param").GetString());
        Assert.Single(created);
    }

    [Theory]
    [InlineData(""","modalities":["text","audio"]""", "audio.model")]   // no synthesizer at all
    [InlineData(""","modalities":["video"]""", "modalities")]
    [InlineData(""","modalities":"audio" """, "modalities")]
    public async Task Without_a_synthesizer_or_with_bad_modalities_it_is_a_bad_request(string extra, string param)
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("x");
        var (status, error) = await h.PostJson("/v1/chat/completions", Request(extra));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, error.GetProperty("error").GetProperty("param").GetString());
    }

    [Theory]
    [InlineData(""","stream":true,"modalities":["text","audio"],"audio":{"format":"wav"}""", "audio.format")]
    [InlineData(""","modalities":["text","audio"],"audio":{"format":"mp3"}""", "audio.format")]
    [InlineData(""","n":2,"modalities":["text","audio"]""", "n")]
    public async Task Unsupported_audio_settings_are_refused(string extra, string param)
    {
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await Create(synthesizer);
        h.Decoder.Script("x");
        var (status, error) = await h.PostJson("/v1/chat/completions", Request(extra));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal(param, error.GetProperty("error").GetProperty("param").GetString());
    }
}
