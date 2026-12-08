using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The audio half (<c>gemma4a</c>, issue #1337) of unsloth/gemma-4-E4B-it-GGUF's <c>mmproj-F16.gguf</c>: the 12-block conformer with clamped linears,
/// loaded with the mmproj as <see cref="AuxiliaryRoles.Mmproj"/> next to the vision tower. Assets in models/gguf/gemma-4-E4B-it (text GGUF Q4_K_M or
/// Q8_0; artifact <c>references/gemma-4-E4B-it-audio-issue-1337.tar.gz</c> holds <c>audio-reference/</c>): <c>jfk.wav</c> (whisper.cpp's 11-s sample,
/// 16 kHz s16 mono) and <c>jfk.embeddings.bin</c> (libmtmd's 275 rows, tests/Sharplight.Families.Tests/tools/mtmd_image_embeddings.c against
/// llama.cpp b12774's CPU build). mtmd_greedy.c on the Q8_0 GGUF and the chat template's prompt
/// <c>&lt;|turn&gt;user\n&lt;__media__&gt;Transcribe this audio.&lt;turn|&gt;\n&lt;|turn&gt;model\n</c> (291 prompt rows) answers with <see cref="ExpectedAnswer"/>
/// and the end of turn (smallest greedy margin 1.01 logits, 0.89 for the end of turn). Since #2379 the log-mel floor follows transformers, not libmtmd
/// (see <see cref="Audio_rows_match_libmtmd"/>); the Q4_K_M answer is the same text either way.
/// </summary>
public class Gemma4E4bAudioTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/gemma-4-E4B-it");
    private static readonly string? Gguf = new[] { "gemma-4-E4B-it-Q4_K_M.gguf", "gemma-4-E4B-it-Q8_0.gguf" }.Select(f => Path.Combine(Dir, f)).FirstOrDefault(File.Exists);
    private static readonly string Mmproj = Path.Combine(Dir, "mmproj-F16.gguf");
    private static readonly string Wav = Path.Combine(Dir, "audio-reference", "jfk.wav");
    private static readonly string Embeddings = Path.Combine(Dir, "audio-reference", "jfk.embeddings.bin");

    private const int Rows = 275;

    private const string ExpectedAnswer = "And so my fellow Americans ask not what your country can do for you ask what you can do for your country.";
    private const int Width = 2560;

    private static bool Available => Gguf is not null && File.Exists(Mmproj) && File.Exists(Wav) && File.Exists(Embeddings);

    private static LlmModel Load(bool gpu)
    {
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Gguf!, Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Audio_rows_match_libmtmd(bool gpu)
    {
        Assert.SkipUnless(Available, "gemma-4-E4B-it GGUF, mmproj or audio references not available");
        using var model = Load(gpu);
        Assert.True(model.SupportsImages);
        Assert.True(model.SupportsAudio);
        using var audio = model.CreateAudioPrompts();
        Assert.Equal("<|audio|>", audio.Marker);
        Assert.True(audio.CausalRows);
        Assert.Equal(16000, audio.SampleRate);
        Assert.Equal(Width, audio.EmbeddingWidth);

        var wav = WavFile.Read(Wav);
        Assert.Equal(Rows, audio.RowsFor(wav));
        var request = audio.WithAudio(new GenerationRequest { PromptTokens = model.Tokenizer.Encode("Hi" + audio.Marker, false, true) }, [wav]);
        var media = Assert.Single(request.PromptMedia);
        Assert.Equal(Rows, media.Content.Rows);
        var ours = audio.Encode([media.Content])[0];

        using var file = File.OpenRead(Embeddings);
        using var reader = new BinaryReader(file);
        Assert.Equal((Rows, Width), (reader.ReadInt32(), reader.ReadInt32()));
        var expected = new float[Rows * Width];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = reader.ReadSingle();
        }

        var (maxAbs, _, rms) = Env.Compare(ours, expected);
        Console.Error.WriteLine($"Gemma 4 E4B audio rows ({(gpu ? "GPU" : "CPU")}) vs libmtmd: max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        // Gemma4AudioFeatures takes ln(mel + 0.001) like transformers' Gemma4AudioFeatureExtractor (#2379), libmtmd ln(max(mel, 0.001)): up to 0.69
        // apart in quiet frames, so the rows differ by 2.57e-2 (CPU) / 2.59e-2 (Vulkan) on fedora-blackwell, worst in the leading silence. Before #2379
        // (llama.cpp's floor) 1.06e-3 on the M6's CPU, 1.42e-3 on Metal (libmtmd rounds the activations to f16 for its f16 weights). The tower
        // against transformers: Gemma4HfAudioTests.
        Assert.True(rms < 3e-2, $"relative rms {rms}");
    }

    [Fact]
    public void Long_recordings_are_encoded_in_30_s_segments()
    {
        Assert.SkipUnless(Available, "gemma-4-E4B-it GGUF, mmproj or audio references not available");
        using var model = Load(false);
        using var audio = model.CreateAudioPrompts();
        // libmtmd: 30-s segments (2999 log-mel frames, 750 rows each); the 5-s rest has 499 frames (125 rows); a 1-sample tail has none.
        Assert.Equal(750 + 750 + 125, audio.RowsFor(new AudioBuffer(new float[65 * 16000], 16000, 1)));
        Assert.Equal(750, audio.RowsFor(new AudioBuffer(new float[(30 * 16000) + 1], 16000, 1)));
        var request = audio.WithAudio(new GenerationRequest { PromptTokens = model.Tokenizer.Encode(audio.Marker, false, true) },
            [new AudioBuffer(new float[35 * 16000], 16000, 1)]);
        var media = Assert.Single(request.PromptMedia);
        var rows = audio.Encode([media.Content])[0];
        Assert.Equal((750 + 125) * Width, rows.Length);
        Assert.All(rows, v => Assert.True(float.IsFinite(v)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Audio_part_through_the_chat_service_matches_libmtmd(bool gpu)
    {
        Assert.SkipUnless(Available, "gemma-4-E4B-it GGUF, mmproj or audio references not available");
        var ct = TestContext.Current.CancellationToken;
        using var model = Load(gpu);
        using var audio = model.CreateAudioPrompts();
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "gemma-4-e4b" }, null, audio);
        Assert.True(service.SupportsAudio);
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: [ChatPart.FromAudio(new AudioData(File.ReadAllBytes(Wav), "wav")), ChatPart.FromText("Transcribe this audio.")])],
            Sampling = SamplingOptions.Greedy, MaxTokens = 40,
        };

        var prompt = service.BuildPrompt(request);
        Assert.EndsWith("<|turn>user\n<|audio|>Transcribe this audio.<turn|>\n<|turn>model\n", prompt.Text);
        // libmtmd's 291 prompt rows: BOS, the text and <|audio> 275 rows <audio|>.
        Assert.Equal(291, service.CountTokens(request));

        var result = await service.Submit(request, ct).CompleteAsync(ct);
        string answer = result.Choices[0].Text ?? "";
        Console.Error.WriteLine($"Gemma 4 E4B audio chat ({(gpu ? "GPU" : "CPU")}): {answer}");
        if (Gguf!.EndsWith("Q8_0.gguf", StringComparison.Ordinal))
        {
            Assert.Equal(ExpectedAnswer, answer);
        }
        else
        {
            // Q4_K_M (the reference is Q8_0's): same words, punctuated ("And so my fellow Americans, ask not … for you, ask …" on fedora-ws).
            static string Words(string s) => string.Concat(s.Where(c => !char.IsPunctuation(c)));
            Assert.Equal(Words(ExpectedAnswer), Words(answer));
        }
    }
}
