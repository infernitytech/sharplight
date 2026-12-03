using System.Text.Json;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// MiniCPM-o 4.5 chat with audio input (#777): openbmb's text GGUF (<c>MiniCPM-o-4_5-gguf</c> Q8_0, preferred when present; with another quantization only the prompt is checked and the answer logged) with the audio GGUF found
/// beside it as the <see cref="AuxiliaryRoles.Audio"/> companion, an audio part through <see cref="ModelService"/> (the README's ASR question, the
/// recording after it) against <c>tests/Sharplight.Families.Tests/tools/minicpmo_audio_chat_reference.py</c>: openbmb's <c>MiniCPMO.chat</c> in float32 on
/// the CPU (bf16 checkpoint), plain greedy (<c>num_beams</c> 1, no repetition penalty: <c>do_sample=False</c> alone is beam search), thinking off. Checks the prompt ids exactly (<c>use_tts_template</c>, one
/// <c>&lt;|audio_start|&gt;</c> <c>&lt;unk&gt;</c> × rows <c>&lt;|audio_end|&gt;</c> group per recording) and the answer. Assets in
/// <c>~/models/gguf/MiniCPM-o-4_5/</c>: the GGUFs (the audio one in <c>audio/</c> or with "audio" in its name) and <c>chat-reference/</c>
/// (<c>&lt;name&gt;.{wav,json}</c>; artifact <c>refs/minicpmo45-audio-chat-issue-777.tar.gz</c>). <c>jfk</c> is one 11-s window, <c>long</c>
/// (29.4 s + 11 s) two batched windows.
/// </summary>
public class MiniCpmoAudioChatTests
{
    private static readonly string Dir = Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO45_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/MiniCPM-o-4_5");

    /// <summary>
    /// The text GGUF: Q8_0 when the folder has it (the answer checks hold on it), else the first other quantization in ordinal order
    /// (not the audio / vision companions, not F16).
    /// </summary>
    private static string? TextGguf()
    {
        if (!Directory.Exists(Dir))
        {
            return null;
        }

        var candidates = Directory.EnumerateFiles(Dir, "MiniCPM-o-4_5-*.gguf").Order(StringComparer.Ordinal)
            .Where(f => !Path.GetFileName(f).Contains("audio", StringComparison.OrdinalIgnoreCase)
                && !Path.GetFileName(f).Contains("vision", StringComparison.OrdinalIgnoreCase)
                && !Path.GetFileName(f).Contains("F16", StringComparison.Ordinal))
            .ToList();
        return candidates.FirstOrDefault(IsQ8_0) ?? candidates.FirstOrDefault();
    }

    private static bool IsQ8_0(string gguf) => Path.GetFileNameWithoutExtension(gguf).EndsWith("Q8_0", StringComparison.OrdinalIgnoreCase);

    [Theory]
    [InlineData("jfk")]
    [InlineData("long")]
    public async Task Audio_part_through_the_chat_service_matches_the_remote_code(string name)
    {
        string? gguf = TextGguf();
        string json = Path.Combine(Dir, "chat-reference", name + ".json");
        Assert.SkipUnless(gguf is not null && File.Exists(json), "MiniCPM-o 4.5 GGUFs or chat references not available");
        var ct = TestContext.Current.CancellationToken;
        var reference = JsonDocument.Parse(File.ReadAllText(json)).RootElement;
        var expectedIds = reference.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        string expectedAnswer = reference.GetProperty("answer").GetString()!;
        int maxNew = reference.GetProperty("generated_ids").GetArrayLength();

        // The audio GGUF comes as a companion found beside the text GGUF.
        Assert.True(TestHost.Loader.Importers.FindCompanions(gguf!).ContainsKey(AuxiliaryRoles.Audio));
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = gguf!, Devices = [Env.Cpu()], ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.True(model.SupportsAudio);
        Assert.True(model.SupportsMediaInput);
        using var audio = model.CreateAudioPrompts();
        using var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 1, mediaInput: true), model.Tokenizer);
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "minicpm-o-4.5" }, null, audio);
        Assert.True(service.SupportsAudio);
        var wav = File.ReadAllBytes(Path.Combine(Dir, "chat-reference", name + ".wav"));
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: [ChatPart.FromText(reference.GetProperty("question").GetString()!), ChatPart.FromAudio(new AudioData(wav, "wav"))])],
            Sampling = SamplingOptions.Greedy, MaxTokens = maxNew, Reasoning = ChatReasoning.Off,
        };

        var prompt = service.BuildPrompt(request);
        var expanded = audio.WithAudio(new GenerationRequest { PromptTokens = prompt.Tokens }, prompt.Audio);
        Assert.Equal(expectedIds, expanded.PromptTokens.ToArray());
        Assert.Equal(reference.GetProperty("audio_rows").GetInt32(), expanded.PromptMedia.Sum(m => m.Content.Rows));
        Assert.Equal(expectedIds.Length, service.CountTokens(request));

        var result = await service.Submit(request, ct).CompleteAsync(ct);
        string answer = result.Choices[0].Text ?? "";
        Console.Error.WriteLine($"MiniCPM-o 4.5 {Path.GetFileName(gguf)} {name}: {answer}");
        Console.Error.WriteLine($"  reference: {expectedAnswer}");
        // With f32 activations on the CPU the answers are equal (checked for both cases). The default 8-bit activations flip a punctuation near tie
        // in the 40-s case ("says" / "says,"), after which the words still follow the reference until the token limit cuts them.
        // The reference answers are checked on openbmb's Q8_0. A coarser quantization (Q4_K_M: "country." for "country", "Atom" for "Adam") drifts
        // from them word by word, so for it the prompt ids and the audio rows above are the check and the answer is only logged.
        if (!IsQ8_0(gguf!))
        {
            Assert.False(string.IsNullOrWhiteSpace(answer));
            Console.Error.WriteLine($"  answer not compared: {Path.GetFileName(gguf)} is not Q8_0");
            return;
        }

        bool f32Activations = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_DOT_EXCLUDE") == "." && Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_GEMM") == "0";
        if (f32Activations || name == "jfk")
        {
            Assert.Equal(expectedAnswer, answer);
            return;
        }

        var ours = Words(answer);
        var theirs = Words(expectedAnswer);
        Assert.True(ours.Length >= theirs.Length * 9 / 10 && ours.SequenceEqual(theirs.Take(ours.Length)), $"words differ: {answer}");
    }

    /// <summary>The lower-case words of a text without punctuation.</summary>
    private static string[] Words(string text)
        => new string([.. text.ToLowerInvariant().Select(c => char.IsLetterOrDigit(c) || c == '\'' ? c : ' ')]).Split(' ', StringSplitOptions.RemoveEmptyEntries);

    [Fact]
    public void Audio_rows_match_the_remote_code()
    {
        string? gguf = TextGguf();
        string rows = Path.Combine(Dir, "chat-reference", "jfk.audio.f32");
        Assert.SkipUnless(gguf is not null && File.Exists(rows), "MiniCPM-o 4.5 GGUFs or chat references not available");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = gguf!, Devices = [Env.Cpu()], ContextLength = 512 }, cancellationToken: TestContext.Current.CancellationToken));
        using var audio = model.CreateAudioPrompts();
        var wav = WavFile.Read(Path.Combine(Dir, "chat-reference", "jfk.wav"));
        int tokens = audio.RowsFor(wav);
        var request = audio.WithAudio(new GenerationRequest { PromptTokens = model.Tokenizer.Encode(AudioPrompts.Placeholder, false, true) }, [wav]);
        Assert.Equal(tokens + 2, request.PromptTokens.Length);
        var media = Assert.Single(request.PromptMedia);
        Assert.Equal(1, media.Start);
        var ours = audio.Encode([media.Content])[0];
        var expected = new float[ours.Length];
        Buffer.BlockCopy(File.ReadAllBytes(rows), 0, expected, 0, expected.Length * sizeof(float));
        float peak = expected.Max(MathF.Abs);
        float worst = ours.Zip(expected, (a, b) => MathF.Abs(a - b)).Max();
        Console.Error.WriteLine($"MiniCPM-o 4.5 audio rows vs the remote code (bf16 checkpoint in f32; ours the F16 GGUF): max |d| {worst:G3} of {peak:G3}");
        // The GGUF's f16 weights against the checkpoint's bf16 ones: the rows agree to a few per mille of the peak.
        Assert.True(worst < 2e-2f * peak, $"max |d| {worst} of {peak}");
    }
}
