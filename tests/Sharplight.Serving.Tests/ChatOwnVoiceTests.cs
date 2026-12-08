using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Spoken chat answers in the chat model's own voice (#1058, MiniCPM-o 4.5): <see cref="ModelServiceOptions.SpeechOutput"/>, the engine's hidden-state sink
/// (<see cref="GenerationRequest.HiddenStates"/>) and <c>/v1/chat/completions</c> with <c>modalities: ["text", "audio"]</c> and no <c>audio.model</c>.
/// </summary>
public sealed class ChatOwnVoiceTests
{
    private const int Width = 4;

    private static string Request(string extra) => """{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0""" + extra + "}";

    private static async Task<ApiHost> Create(FakeChatSpeechOutput voice, Action<IServiceCollection>? services = null)
    {
        var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 256, SpeechOutput = voice }, services: services);
        h.Decoder.HiddenSize = Width;
        return h;
    }

    /// <summary>The answer's tokens and, per token, the fake decoder's hidden row of it: [token, position in the slot, slot, 0].</summary>
    private static void AssertSpokenRows(FakeChatSpeechOutput voice, string answer)
    {
        var (tokens, hidden, _) = Assert.Single(voice.Spoken);
        Assert.Equal(Encoding.UTF8.GetBytes(answer).Select(b => (int)b), tokens);
        Assert.Equal(tokens.Length * Width, hidden.Length);
        for (int i = 0; i < tokens.Length; i++)
        {
            Assert.Equal(tokens[i], hidden[i * Width]);
            if (i > 0)
            {
                Assert.Equal(hidden[(i - 1) * Width + 1] + 1, hidden[i * Width + 1]);   // consecutive positions
            }
        }
    }

    [Fact]
    public async Task Engine_hands_the_sink_every_fed_answer_token_and_the_end()
    {
        var d = new FakeBatchDecoder(1) { HiddenSize = Width };
        d.Script("hello");
        using var e = T.Sequential(d);
        var sink = new RecordingSink();
        var r = await e.Submit(new GenerationRequest { PromptTokens = T.Prompt("hi"), MaxTokens = 100, Sampling = SamplingOptions.Greedy, HiddenStates = sink }, TestContext.Current.CancellationToken)
            .CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("hello", r.Text);
        Assert.Equal((FinishReason.Stop, 5), sink.End);
        Assert.Equal("hello", Encoding.UTF8.GetString([.. sink.Tokens.Take(sink.End!.Value.Fed).Select(t => (byte)t)]));
        Assert.Equal(Enumerable.Range(3, 5).Select(p => (float)p), sink.Positions.Take(5));   // prompt rows (3) are left out

        // Ended by the length: the last sampled token was never fed.
        d.Script("abcdefghij");
        sink = new RecordingSink();
        await e.Submit(new GenerationRequest { PromptTokens = T.Prompt("x"), MaxTokens = 4, Sampling = SamplingOptions.Greedy, HiddenStates = sink }, TestContext.Current.CancellationToken)
            .CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal((FinishReason.Length, 3), sink.End);
        Assert.Equal("abc", Encoding.UTF8.GetString([.. sink.Tokens.Take(3).Select(t => (byte)t)]));
    }

    /// <summary>
    /// A sink that wants the prompt (#1029, Qwen2.5-Omni's talker) gets every row from the start of the prompt; through the chat service the prompt gets the
    /// voice's system prompt (unless the conversation has one), is computed in full and its tokens, positions and media rows come with the answer's rows.
    /// </summary>
    [Fact]
    public async Task Prompt_rows_reach_a_voice_that_reads_the_whole_turn()
    {
        var d = new FakeBatchDecoder(1) { HiddenSize = Width };
        d.Script("ok");
        using (var e = T.Sequential(d))
        {
            var sink = new RecordingSink { IncludesPrompt = true };
            await e.Submit(new GenerationRequest { PromptTokens = T.Prompt("hi"), MaxTokens = 100, Sampling = SamplingOptions.Greedy, HiddenStates = sink, BypassPrefixCache = true },
                TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            Assert.Equal((FinishReason.Stop, 2), sink.End);
            Assert.Equal(Enumerable.Range(0, 5).Select(p => (float)p), sink.Positions.Take(5));   // the 3 prompt rows, then "ok"
            Assert.Equal("ok", Encoding.UTF8.GetString([.. sink.Tokens.Skip(3).Take(2).Select(t => (byte)t)]));
        }

        var voice = new FakeChatSpeechOutput { IncludesPrompt = true };
        await using var h = await Create(voice);
        h.Decoder.Script("Yes.");
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var request = new ChatRequest { Messages = [new ChatTurn("user", "hi")], Speech = answer, Sampling = SamplingOptions.Greedy };
        var prompt = h.Model.BuildPrompt(request);
        Assert.Contains("Speak.", prompt.Text);
        Assert.DoesNotContain("Speak.", h.Model.BuildPrompt(request with { Messages = [new ChatTurn("system", "Mine."), new ChatTurn("user", "hi")] }).Text);
        await h.Model.Submit(request, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        await foreach (var _ in answer.ReadAudioAsync(TestContext.Current.CancellationToken))
        {
        }

        var rows = Assert.Single(voice.Rows);
        Assert.Equal(prompt.Tokens.Length, rows.PromptRows);
        Assert.Equal(prompt.Tokens.ToArray(), rows.Tokens[..rows.PromptRows]);
        Assert.Equal("Yes.", Encoding.UTF8.GetString([.. rows.Tokens[rows.PromptRows..].Select(t => (byte)t)]));
        Assert.Equal(Enumerable.Range(0, rows.PromptRows), rows.PromptPositions);
        Assert.Equal(rows.PromptRows, rows.NextPosition);
        Assert.Equal(1, rows.PositionAxes);
        Assert.All(rows.MediaRows, Assert.False);
        for (int i = 0; i < rows.Tokens.Length; i++)
        {
            Assert.Equal(rows.Tokens[i], rows.Hidden[i * Width]);
            Assert.Equal(i, rows.Hidden[i * Width + 1]);   // the fake decoder's position of the row
        }
    }

    /// <summary>
    /// #1978: the serving model's <see cref="ModelServiceOptions.SpokenFirstAudioHold"/> (hosting <c>spokenFirstAudioHold</c>) reaches the spoken answers it
    /// starts; an answer's own <see cref="ChatSpokenAnswer.FirstAudioHold"/> wins over it.
    /// </summary>
    [Fact]
    public async Task The_models_first_audio_hold_reaches_its_spoken_answers()
    {
        var voice = new FakeChatSpeechOutput();
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions
        {
            ModelName = "fake-model", DefaultMaxTokens = 256, SpeechOutput = voice, SpokenFirstAudioHold = TimeSpan.FromMilliseconds(250),
        });
        h.Decoder.HiddenSize = Width;
        foreach (var (own, expected) in new (TimeSpan?, TimeSpan)[] { (null, TimeSpan.FromMilliseconds(250)), (TimeSpan.Zero, TimeSpan.Zero) })
        {
            h.Decoder.Script("Yes.");
            using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
            answer.FirstAudioHold = own;
            Assert.Equal(own ?? TimeSpan.FromSeconds(1), answer.FirstAudioHoldInEffect);   // before a model starts it: its own, else the built-in 1 s
            var request = new ChatRequest { Messages = [new ChatTurn("user", "hi")], Speech = answer, Sampling = SamplingOptions.Greedy };
            await h.Model.Submit(request, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            await foreach (var _ in answer.ReadAudioAsync(TestContext.Current.CancellationToken))
            {
            }

            Assert.Equal(expected, answer.FirstAudioHoldInEffect);
        }
    }

    [Fact]
    public void Engine_refuses_a_sink_on_a_decoder_without_hidden_states()
    {
        using var e = T.Sequential(new FakeBatchDecoder(1));
        var ex = Assert.Throws<EngineException>(() => e.Submit(new GenerationRequest { PromptTokens = T.Prompt("hi"), HiddenStates = new RecordingSink() }, TestContext.Current.CancellationToken));
        Assert.Equal("invalid_request", ex.Code);
    }

    [Fact]
    public async Task Spoken_requests_render_the_speech_template_and_need_one_choice()
    {
        var voice = new FakeChatSpeechOutput();
        await using var h = await Create(voice);
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var request = new ChatRequest { Messages = [new ChatTurn("user", "hi")], Speech = answer };
        Assert.Contains("<tts>", h.Model.BuildPrompt(request).Text);
        Assert.DoesNotContain("<tts>", h.Model.BuildPrompt(request with { Speech = null }).Text);
        Assert.Throws<EngineException>(() => h.Model.Submit(request with { N = 2 }, TestContext.Current.CancellationToken));
    }

    /// <summary>
    /// MiniCPM-o 2.6 (#1162): a voice with its own chat template (the release's <c>default_tts_chat_template</c>) renders the spoken prompt with it instead of the
    /// model's template; the prompt ends in the speaker and TTS spans and gets no default system prompt.
    /// </summary>
    [Fact]
    public async Task A_voice_with_its_own_template_renders_the_spoken_prompt_with_it()
    {
        var voice = new FakeChatSpeechOutput { Template = Architectures.MiniCpmo26ChatSpeech.TtsChatTemplate };
        await using var h = await Create(voice);
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var request = new ChatRequest { Messages = [new ChatTurn("user", "hi")], Speech = answer };
        Assert.Equal("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<|spk_bos|><|spk|><|spk_eos|><|tts_bos|>", h.Model.BuildPrompt(request).Text);
        Assert.DoesNotContain("<|spk|>", h.Model.BuildPrompt(request with { Speech = null }).Text);
    }

    /// <summary>
    /// MiniCPM-o 2.6's speaker row is the final hidden state of the prompt's last <c>&lt;|spk|&gt;</c> (<c>_get_last_spk_embeds</c>), and the spoken text the answer
    /// up to <c>&lt;|tts_eos|&gt;</c> (#1162).
    /// </summary>
    [Fact]
    public void MiniCpmo26_speaks_the_answer_text_with_the_speaker_row_of_the_prompt()
    {
        const int Spk = 300;
        int[] prompt = [1, Spk, 2, Spk, 3];
        int[] answer = [.. Encoding.UTF8.GetBytes(" Hello there.<|tts_eos|>").Select(b => (int)b)];
        int[] tokens = [.. prompt, .. answer];
        var hidden = new float[tokens.Length * Width];
        for (int i = 0; i < tokens.Length; i++)
        {
            hidden[i * Width] = i;
        }

        var rows = new ChatAnswerRows(tokens, hidden, Width, prompt.Length);
        Assert.Equal([3f, 0, 0, 0], Architectures.MiniCpmo26ChatSpeech.SpeakerRow(rows, Spk));
        Assert.Equal("Hello there.", Architectures.MiniCpmo26ChatSpeech.SpokenText(new FakeTokenizer(), rows));
        Assert.Throws<InvalidOperationException>(() => Architectures.MiniCpmo26ChatSpeech.SpeakerRow(rows with { PromptRows = 1 }, Spk));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(4)]   // the voice speaks while the text is generated (#1158)
    public async Task NonStreaming_answer_is_spoken_in_the_models_voice_from_its_hidden_states(int streamingChunk)
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = streamingChunk };
        await using var h = await Create(voice);
        h.Decoder.Script("One two three.");
        var (status, body) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"],"audio":{"voice":"warm","format":"pcm16"}"""));
        Assert.Equal(HttpStatusCode.OK, status);
        var message = body.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal(JsonValueKind.Null, message.GetProperty("content").ValueKind);
        var audio = message.GetProperty("audio");
        Assert.Equal("One two three.", audio.GetProperty("transcript").GetString());
        Assert.Equal(FakeChatSpeechOutput.Rate, audio.GetProperty("sample_rate").GetInt32());
        Assert.Equal("One two three.".Length * 10 * 2, Convert.FromBase64String(audio.GetProperty("data").GetString()!).Length);
        AssertSpokenRows(voice, "One two three.");
        Assert.Equal("warm", voice.Spoken[0].Voice);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(4)]   // the voice speaks while the text is generated (#1158)
    public async Task Streaming_sends_the_models_audio_after_the_text_and_before_the_finish(int streamingChunk)
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = streamingChunk };
        await using var h = await Create(voice);
        h.Decoder.Script("Hi there.");
        var events = await h.PostSse("/v1/chat/completions", Request(""","stream":true,"modalities":["text","audio"]"""));
        Assert.Equal("[DONE]", events[^1].Data);
        var deltas = events[..^1].Select(e => JsonDocument.Parse(e.Data).RootElement.GetProperty("choices")[0]).ToList();
        var audio = deltas.Where(d => d.GetProperty("delta").TryGetProperty("audio", out _)).Select(d => d.GetProperty("delta").GetProperty("audio")).ToList();
        Assert.Equal("Hi there.", string.Concat(audio.Where(a => a.TryGetProperty("transcript", out _)).Select(a => a.GetProperty("transcript").GetString())));
        Assert.Equal("Hi there.".Length, audio.Count(a => a.TryGetProperty("data", out _)));
        int lastTranscript = deltas.FindLastIndex(d => d.GetProperty("delta").TryGetProperty("audio", out var a) && a.TryGetProperty("transcript", out _));
        int firstData = deltas.FindIndex(d => d.GetProperty("delta").TryGetProperty("audio", out var a) && a.TryGetProperty("data", out _));
        int lastData = deltas.FindLastIndex(d => d.GetProperty("delta").TryGetProperty("audio", out var a) && a.TryGetProperty("data", out _));
        int finish = deltas.FindIndex(d => d.GetProperty("finish_reason").ValueKind == JsonValueKind.String);
        Assert.True(lastTranscript < firstData);
        Assert.True(lastData < finish);
        Assert.Equal("stop", deltas[finish].GetProperty("finish_reason").GetString());
        AssertSpokenRows(voice, "Hi there.");
    }

    [Fact]
    public async Task A_named_speech_model_wins_over_the_models_voice()
    {
        var voice = new FakeChatSpeechOutput();
        using var synthesizer = new FakeSpeechSynthesizer();
        await using var h = await Create(voice, s => s.AddSharplightSpeechSynthesizer(synthesizer, "tts"));
        h.Decoder.Script("Hi.");
        var (status, _) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"],"audio":{"model":"tts"}"""));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("Hi.", synthesizer.LastText);
        Assert.Empty(voice.Spoken);
        Assert.False(h.Decoder.CaptureHiddenStates);
    }

    [Fact]
    public async Task An_unknown_voice_is_a_bad_request()
    {
        var voice = new FakeChatSpeechOutput();
        await using var h = await Create(voice);
        h.Decoder.Script("x");
        var (status, error) = await h.PostJson("/v1/chat/completions", Request(""","modalities":["text","audio"],"audio":{"voice":"alloy"}"""));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("audio.voice", error.GetProperty("error").GetProperty("param").GetString());
    }

    private sealed class RecordingSink : IHiddenStateSink
    {
        public bool IncludesPrompt { get; init; }

        public List<int> Tokens { get; } = [];

        public List<float> Positions { get; } = [];

        public (FinishReason Reason, int Fed)? End { get; private set; }

        public void Rows(int position, ReadOnlySpan<int> tokens, ReadOnlySpan<float> hidden)
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                int p = position + i;
                while (Tokens.Count <= p)
                {
                    Tokens.Add(-1);
                    Positions.Add(-1);
                }

                Tokens[p] = tokens[i];
                Positions[p] = hidden[i * Width + 1];
            }
        }

        public void Complete(FinishReason reason, int fed, Exception? failure) => End = (reason, fed);
    }
}
