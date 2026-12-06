using System.Text.Json;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tests;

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

    /// <summary>The CPU, or the GPU under test (<see cref="Env.Vulkan"/>: <c>SHARPLIGHT_TEST_PROVIDER=vulkan|cuda|metal</c>); skips without a GPU.</summary>
    private static DeviceSlot Device(bool gpu)
    {
        if (!gpu)
        {
            return Env.Cpu();
        }

        var slot = Env.Vulkan();
        Assert.SkipWhen(slot is null, "no GPU");
        return slot!;
    }

    [Theory]
    [InlineData("jfk", false)]
    [InlineData("long", false)]
    [InlineData("jfk", true)]
    [InlineData("long", true)]
    public async Task Audio_part_through_the_chat_service_matches_the_remote_code(string name, bool gpu)
    {
        string? gguf = TextGguf();
        string json = Path.Combine(Dir, "chat-reference", name + ".json");
        Assert.SkipUnless(gguf is not null && File.Exists(json), "MiniCPM-o 4.5 GGUFs or chat references not available");
        // The audio GGUF comes as a companion found beside the text GGUF.
        Assert.True(TestHost.Loader.Importers.FindCompanions(gguf!).ContainsKey(AuxiliaryRoles.Audio));
        var (answer, expectedAnswer) = await Chat(gguf!, Path.Combine(Dir, "chat-reference"), name, gpu);
        Console.Error.WriteLine($"MiniCPM-o 4.5 {Path.GetFileName(gguf)} {name} on {(gpu ? TestGpu.ProviderName : "cpu")}: {answer}");
        Console.Error.WriteLine($"  reference: {expectedAnswer}");
        // With f32 activations on the CPU the answers are equal (checked for both cases). The default 8-bit activations flip punctuation near ties,
        // after which the words still follow the reference until the token limit cuts them: the 40-s case ("says" / "says,"), and on an AVX2 host
        // (EPYC 7543, #847) also the 11-s one ("And so" / "And so,"). CUDA (#847, RTX 5090) gives the 11-s answer exactly and flips "Americans,"
        // in the 40-s one, so 8-bit CPU activations and GPUs compare words.
        // The reference answers are checked on openbmb's Q8_0. A coarser quantization (Q4_K_M: "country." for "country", "Atom" for "Adam") drifts
        // from them word by word, so for it the prompt ids and the audio rows above are the check and the answer is only logged.
        if (!IsQ8_0(gguf!))
        {
            Assert.False(string.IsNullOrWhiteSpace(answer));
            Console.Error.WriteLine($"  answer not compared: {Path.GetFileName(gguf)} is not Q8_0");
            return;
        }

        bool f32Activations = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_DOT_EXCLUDE") == "." && Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_INT_GEMM") == "0";
        if (!gpu && f32Activations)
        {
            Assert.Equal(expectedAnswer, answer);
            return;
        }

        AssertWordsFollow(expectedAnswer, answer);
    }

    /// <summary>
    /// MiniCPM-o 2.6 (#847): openbmb's safetensors release (<c>~/models/hf/MiniCPM-o-2_6</c>, or <c>SHARPLIGHT_MINICPMO26_DIR</c>; the pooled Whisper tower
    /// comes with the checkpoint, #780) against the same script's references of its own <c>MiniCPMO.chat</c> (<c>chat-reference/</c> in that folder, artifact
    /// <c>refs/minicpmo26-audio-chat-issue-847.tar.gz</c>; transformers 4.44.2, f32 CPU, <c>sampling=False, num_beams=1, repetition_penalty=1.0</c>) on the
    /// 4.5 cases' recordings. 2.6's prompt differs from 4.5's: one group of 25 rows per second (<c>chunk_input=True</c>) and the release's
    /// <c>default_tts_chat_template</c> (no system prompt, <c>&lt;|spk_bos|&gt;&lt;|spk|&gt;&lt;|spk_eos|&gt;&lt;|tts_bos|&gt;</c>); its answer ends in <c>&lt;|tts_eos|&gt;</c>.
    /// </summary>
    [Theory]
    [InlineData("jfk", false)]
    [InlineData("long", false)]
    [InlineData("jfk", true)]
    [InlineData("long", true)]
    public async Task MiniCpmo26_audio_part_through_the_chat_service_matches_the_remote_code(string name, bool gpu)
    {
        string dir = Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO26_DIR")
            ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/MiniCPM-o-2_6");
        Assert.SkipUnless(ModelFiles.IsHfCheckpoint(dir) && File.Exists(Path.Combine(dir, "chat-reference", name + ".json")),
            "MiniCPM-o 2.6 checkpoint or chat references not available");
        var (answer, expectedAnswer) = await Chat(dir, Path.Combine(dir, "chat-reference"), name, gpu);
        Console.Error.WriteLine($"MiniCPM-o 2.6 {name} on {(gpu ? TestGpu.ProviderName : "cpu")}: {answer}");
        Console.Error.WriteLine($"  reference: {expectedAnswer}");
        AssertWordsFollow(expectedAnswer, answer);
    }

    /// <summary>Our answer's words follow the reference's (punctuation and case aside) for at least 90 % of them (a near-tie flip may lengthen the answer until the token limit cuts it).</summary>
    private static void AssertWordsFollow(string expected, string answer)
    {
        var ours = Words(answer);
        var theirs = Words(expected);
        Assert.True(ours.Length >= theirs.Length * 9 / 10 && ours.SequenceEqual(theirs.Take(ours.Length)), $"words differ: {answer}");
    }

    /// <summary>
    /// Loads the model on the CPU or the GPU under test, checks the prompt of the reference case <paramref name="name"/> (ids, audio rows, token count)
    /// and answers it greedily through <see cref="ModelService"/>.
    /// </summary>
    /// <returns>Our answer and the reference's.</returns>
    private static async Task<(string Answer, string Expected)> Chat(string modelPath, string referenceDir, string name, bool gpu)
    {
        var device = Device(gpu);
        var ct = TestContext.Current.CancellationToken;
        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(referenceDir, name + ".json"))).RootElement;
        var expectedIds = reference.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        string expectedAnswer = reference.GetProperty("answer").GetString()!;
        int maxNew = reference.GetProperty("generated_ids").GetArrayLength();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = modelPath, Devices = [device], ContextLength = 2048 }, cancellationToken: ct));
        Assert.True(model.SupportsAudio);
        Assert.True(model.SupportsMediaInput);
        using var audio = model.CreateAudioPrompts();
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "minicpm-o" }, null, audio);
        Assert.True(service.SupportsAudio);
        var wav = File.ReadAllBytes(Path.Combine(referenceDir, name + ".wav"));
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
        return (result.Choices[0].Text ?? "", expectedAnswer);
    }

    /// <summary>The lower-case words of a text without punctuation.</summary>
    private static string[] Words(string text)
        => new string([.. text.ToLowerInvariant().Select(c => char.IsLetterOrDigit(c) || c == '\'' ? c : ' ')]).Split(' ', StringSplitOptions.RemoveEmptyEntries);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Audio_rows_match_the_remote_code(bool gpu)
    {
        string? gguf = TextGguf();
        string rows = Path.Combine(Dir, "chat-reference", "jfk.audio.f32");
        Assert.SkipUnless(gguf is not null && File.Exists(rows), "MiniCPM-o 4.5 GGUFs or chat references not available");
        var device = Device(gpu);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = gguf!, Devices = [device], ContextLength = 512 }, cancellationToken: TestContext.Current.CancellationToken));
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
        Console.Error.WriteLine($"MiniCPM-o 4.5 audio rows on {(gpu ? TestGpu.ProviderName : "cpu")} vs the remote code (bf16 checkpoint in f32; ours the F16 GGUF): max |d| {worst:G3} of {peak:G3}");
        // The GGUF's f16 weights against the checkpoint's bf16 ones: the rows agree to a few per mille of the peak.
        Assert.True(worst < 2e-2f * peak, $"max |d| {worst} of {peak}");
    }
}
