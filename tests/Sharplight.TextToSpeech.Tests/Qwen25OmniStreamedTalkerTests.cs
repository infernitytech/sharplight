using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Qwen2.5-Omni's talker following the thinker (#1194, <see cref="Qwen25OmniChatSpeech.Streaming"/>): it starts once the prompt's rows and the answer's first row
/// are final and reads each later answer row at the decode step that needs it. Its codes (same seed) are those of the whole-answer path, both for rows fed by
/// hand one at a time and through the chat path, where the spoken audio is the same and the first audio comes before the text is complete. Tiny random release
/// (<c>~/models/hf/tiny-random-qwen2_5-omni-speech</c>) and Qwen2.5-Omni-3B (<c>SHARPLIGHT_QWEN25_OMNI_DIR</c> or <c>~/models/hf/Qwen2.5-Omni-3B</c>).
/// </summary>
public class Qwen25OmniStreamedTalkerTests
{
    private static readonly string s_hf = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf");

    private static readonly SamplingOptions s_talker = new() { Temperature = 0.9f, TopK = 40, TopP = 0.8f, MinP = 0f, RepetitionPenalty = 1.05f, Seed = 1194 };

    private static string Folder(string model) => model == "tiny" ? Path.Combine(s_hf, "tiny-random-qwen2_5-omni-speech")
        : Environment.GetEnvironmentVariable("SHARPLIGHT_QWEN25_OMNI_DIR") is { Length: > 0 } dir ? dir : Path.Combine(s_hf, "Qwen2.5-Omni-3B");

    private static TaskModel LoadThinker(DeviceSlot slot, string model)
        => TaskModel.Load(TtsModels.Services.GetRequiredService<ModelLoader>(), new TaskLoadOptions { ModelPath = Folder(model), Devices = [slot], ContextLength = 2048 });

    private static string Question(string model) => model == "tiny" ? "Hello there, how are you?" : "Tell me a short story about a cat, in three sentences.";

    private static int AnswerTokens(string model) => model == "tiny" ? 24 : 96;

    /// <summary>
    /// The thinker's rows of a turn (through the chat path, whole-answer mode) are fed by hand into a <see cref="ChatAnswerStream"/> as the engine would (the
    /// prompt in one step, then one answer row per step, with a pause before each); the streamed talker's codes are the whole-answer talker's, past the text
    /// eos and pad rows.
    /// </summary>
    [Theory]
    [InlineData("tiny")]
    [InlineData("3b")]
    public async Task Streamed_rows_give_the_whole_answers_codes(string model)
    {
        TtsModels.Require(Path.Combine(Folder(model), "config.json"), Path.Combine(Folder(model), "spk_dict.pt"));
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(false);
        using var thinker = LoadThinker(slot, model);
        var rows = await ThinkerRows(thinker, model, ct);
        using var talkerModel = TtsModels.Load(slot, Path.Combine(Folder(model), "talker"));
        using var talker = Assert.IsType<Qwen25OmniTalker>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<Qwen25OmniTalker>(talkerModel));
        using var speech = new Qwen25OmniChatSpeech(thinker.Definition, _ => throw new InvalidOperationException("not loaded"), CancellationToken.None);
        int answer = rows.Tokens.Length - rows.PromptRows;
        int max = answer + 16;   // past the eos and pad rows (the release's talker usually ends on its own before that)
        var (input, positions, axes) = speech.TalkerInput(talker, rows, "Chelsie");
        var whole = talker.Codes(input, positions, axes, s_talker, max, ct);

        var stream = new ChatAnswerStream
        {
            Prompt = new ChatAnswerPrompt(rows.PromptRows, rows.PromptPositions, rows.PositionAxes, rows.NextPosition, rows.MediaRows),
        };
        int e = rows.Width;
        var feeder = Task.Run(async () =>
        {
            stream.Rows(0, rows.Tokens.AsSpan(0, rows.PromptRows), rows.Hidden.AsSpan(0, rows.PromptRows * e));
            for (int i = rows.PromptRows; i < rows.Tokens.Length; i++)
            {
                await Task.Delay(5, ct);
                stream.Rows(i, rows.Tokens.AsSpan(i, 1), rows.Hidden.AsSpan(i * e, e));
            }

            await Task.Delay(5, ct);
            stream.Complete(rows.Tokens.Length, speak: true);
        }, ct);
        var streamed = await Task.Run(() =>
        {
            var (prompt, reply, p, a) = speech.StreamedTalkerInput(talker, stream, "Chelsie", ct) ?? throw new InvalidOperationException("no answer row");
            Assert.Equal(input.Prompt, prompt);
            Assert.Equal(positions, p);
            return talker.Codes(prompt, reply, p, a, s_talker, max, ct);
        }, ct);
        await feeder;
        ParityReport.Write($"Qwen2.5-Omni {model} talker following the thinker (#1194): {answer} answer rows, {whole.Length} codes whole, {streamed.Length} streamed, "
            + $"{(whole.SequenceEqual(streamed) ? "identical" : "different")}");
        Assert.NotEmpty(whole);
        Assert.Equal(whole, streamed);
    }

    /// <summary>
    /// The chat path in both modes (same thinker answer, same talker seed) on a long answer (more answer rows than the 72 codes of token2wav's first window):
    /// the first two audio chunks are the same; following the thinker, the talker has token2wav's first window of codes before the text is complete and the
    /// first audio comes earlier than after the whole text. The times are reported. Speaking stops after those chunks (CPU token2wav is far slower than real
    /// time).
    /// </summary>
    /// <remarks>
    /// <para>3B only: the tiny random talker's codes fall outside token2wav's codebook.</para>
    /// <para>
    /// Whether the first audio also comes before the text is complete is not asserted (#1454): it needs token2wav's first window (DiT + BigVGAN on CPU, on
    /// cores shared with the thinker) to finish while the thinker still writes the answer's last ~115 rows, a ratio of CPU speeds that holds on a Ryzen 9
    /// 9950X (#1194: 31.7 s vs 33.8 s) but not on an Apple M6, where the talker has its 72nd code at 8 s and token2wav's first window then takes 23 s
    /// (17.6 s alone) against a text done at 27.5 s (docs/benchmarks/1454.md). The streaming itself is what is checked: the talker's 72nd code before the
    /// text is done, and the first audio earlier than after the whole text.
    /// </para>
    /// </remarks>
    [Fact]
    public async Task Streamed_chat_answer_speaks_the_same_audio_earlier()
    {
        const string model = "3b";
        const int Chunks = 2;
        const int FirstWindowCodes = 72;   // token2wav's first window: (ChunkBlocks + AheadBlocks) blocks of 24 frames, 2 frames per code
        TtsModels.Require(Path.Combine(Folder(model), "config.json"), Path.Combine(Folder(model), "spk_dict.pt"));
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(false);
        var paired = TtsModels.Services.GetRequiredService<ModelLoader>().Importers.FindPairedModels(Folder(model));
        using var thinker = LoadThinker(slot, model);
        using var llm = new LlmModel(thinker, leaveOpen: true);
        using var engine = llm.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 });
        const string Question = "Tell me a story about a cat who learns to fly, in about 150 words.";
        // A text-only answer first, so neither timed run pays for the thinker's first steps.
        await new ModelService(engine).Submit(new ChatRequest { Messages = [new ChatTurn("user", Question)], MaxTokens = 4 }, ct).CompleteAsync(ct);
        var results = new List<(string Text, int Tokens, float[] Audio, TimeSpan FirstAudio, TimeSpan TextDone, TimeSpan WindowCodes)>();
        foreach (bool streaming in (bool[])[false, true])
        {
            var clock = new Stopwatch();
            var codeTimes = new List<TimeSpan>();
            using var speech = new Qwen25OmniChatSpeech(thinker.Definition, _ => (TtsModels.Load(slot, paired[Vision.AuxiliaryRoles.SpeechGenerator]),
                TtsModels.Load(slot, paired[Vision.AuxiliaryRoles.SpeechDecoder])), CancellationToken.None)
            {
                TalkerSampling = s_talker,
                Streaming = streaming,
                CodeProduced = _ =>
                {
                    lock (codeTimes)
                    {
                        codeTimes.Add(clock.Elapsed);
                    }
                },
            };
            var service = new ModelService(engine, new ModelServiceOptions { SpeechOutput = speech });
            await speech.GetVoicesAsync(cancellationToken: ct);   // loads the talker and token2wav outside the timing
            using var answer = await speech.BeginAnswerAsync("Chelsie", cancellationToken: ct);
            var request = new ChatRequest
            {
                Messages = [new ChatTurn("user", Question)], MaxTokens = 192, Sampling = SamplingOptions.Greedy, Speech = answer,
            };
            clock.Start();
            var first = TimeSpan.Zero;
            var reading = Task.Run(async () =>
            {
                var samples = new List<float>();
                int chunks = 0;
                await foreach (var chunk in answer.ReadAudioAsync(ct))
                {
                    if (chunks == 0)
                    {
                        first = clock.Elapsed;
                    }

                    samples.AddRange(chunk.ToMono().Samples.Span);
                    if (++chunks == Chunks)
                    {
                        break;
                    }
                }

                answer.Dispose();   // stops speaking
                return samples.ToArray();
            }, ct);
            var result = await service.Submit(request, ct).CompleteAsync(ct);
            var textDone = clock.Elapsed;
            var audio = await reading.WaitAsync(TimeSpan.FromMinutes(10), ct);
            TimeSpan windowCodes;
            lock (codeTimes)
            {
                windowCodes = codeTimes.Count >= FirstWindowCodes ? codeTimes[FirstWindowCodes - 1] : TimeSpan.MaxValue;
            }

            results.Add((result.Choices[0].Text, result.Usage.CompletionTokens, audio, first, textDone, windowCodes));
        }

        var (wholeRun, streamedRun) = (results[0], results[1]);
        ParityReport.Write($"Qwen2.5-Omni {model} chat answer cpu (#1194), {streamedRun.Tokens} tokens, first {Chunks} audio chunks ({streamedRun.Audio.Length / 24000.0:F2} s): "
            + $"after the text {wholeRun.FirstAudio.TotalSeconds:F2} s to the first audio (text {wholeRun.TextDone.TotalSeconds:F2} s, code {FirstWindowCodes} "
            + $"{wholeRun.WindowCodes.TotalSeconds:F2} s); following the thinker {streamedRun.FirstAudio.TotalSeconds:F2} s (text {streamedRun.TextDone.TotalSeconds:F2} s, "
            + $"code {FirstWindowCodes} {streamedRun.WindowCodes.TotalSeconds:F2} s); same audio: {wholeRun.Audio.AsSpan().SequenceEqual(streamedRun.Audio)}");
        Assert.Equal(wholeRun.Text, streamedRun.Text);
        Assert.True(streamedRun.Tokens > FirstWindowCodes, $"{streamedRun.Tokens} answer tokens");
        Assert.NotEmpty(streamedRun.Audio);
        Assert.Equal(wholeRun.Audio, streamedRun.Audio);
        Assert.True(wholeRun.FirstAudio >= wholeRun.TextDone, "the whole-answer path speaks after the text");
        Assert.True(wholeRun.WindowCodes >= wholeRun.TextDone, "the whole-answer talker starts after the text");
        Assert.True(streamedRun.WindowCodes < streamedRun.TextDone,
            $"code {FirstWindowCodes} at {streamedRun.WindowCodes} following the thinker, text done {streamedRun.TextDone}: the talker does not keep up with the thinker");
        Assert.True(streamedRun.FirstAudio < wholeRun.FirstAudio, $"first audio {streamedRun.FirstAudio} following the thinker, {wholeRun.FirstAudio} after the text");
    }

    private static async Task<ChatAnswerRows> ThinkerRows(TaskModel thinker, string model, CancellationToken ct)
    {
        using var llm = new LlmModel(thinker, leaveOpen: true);
        using var engine = llm.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 });
        var service = new ModelService(engine);
        var captured = new TaskCompletionSource<ChatAnswerRows>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var answer = new ChatSpokenAnswer("Chelsie", 24000, new Dictionary<string, object?>(), [], (ChatAnswerRows rows, CancellationToken _) =>
        {
            captured.TrySetResult(rows);
            return AsyncEnumerable.Empty<AudioBuffer>();
        }, includesPrompt: true, systemPrompt: Qwen25OmniChatSpeech.SystemPrompt);
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", Question(model))], MaxTokens = AnswerTokens(model), Sampling = SamplingOptions.Greedy, Speech = answer,
        };
        await service.Submit(request, ct).CompleteAsync(ct);
        return await captured.Task.WaitAsync(TimeSpan.FromMinutes(5), ct);
    }
}
