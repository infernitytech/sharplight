using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The audio half (<c>gemma4ua</c>, issue #882) of Google's gemma-4-12B-it-qat-q4_0-gguf mmproj: the encoder-free waveform-frames tower (640-sample
/// frames, weightless RMS norm, <c>mm.a.input_projection</c>) loaded with the mmproj as <see cref="AuxiliaryRoles.Mmproj"/>, which serves the vision
/// tower too. Assets in models/gguf/gemma-4-12b-it-qat-q4_0/audio-reference: <c>voice.wav</c> (3 s, 16 kHz float32 mono; MiniCPM-o 4.5's
/// <c>assistant_male_voice</c> resampled), <c>voice.embeddings.bin</c> (libmtmd's 75 rows, tests/Sharplight.Families.Tests/tools/mtmd_image_embeddings.c
/// against llama.cpp b12774's CPU build), <c>voice.numpy.bin</c> (tools/gemma4ua_reference.py: float64 on the mmproj's weights) and the greedy answer of mtmd_greedy.c on
/// <c>&lt;|turn&gt;user\n&lt;__media__&gt;Transcribe this audio.&lt;turn|&gt;\n&lt;|turn&gt;model\n&lt;|channel&gt;thought\n&lt;channel|&gt;</c>
/// (95 prompt rows; the smallest greedy margin before the end of turn is 0.63 logits, at step 1).
/// </summary>
public class Gemma4UnifiedAudioTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/gemma-4-12b-it-qat-q4_0");
    private static readonly string Gguf = Path.Combine(Dir, "gemma-4-12b-it-qat-q4_0.gguf");
    private static readonly string Mmproj = Path.Combine(Dir, "mmproj-gemma-4-12b-it-qat-q4_0.gguf");
    private static readonly string Wav = Path.Combine(Dir, "audio-reference", "voice.wav");
    private static readonly string Embeddings = Path.Combine(Dir, "audio-reference", "voice.embeddings.bin");
    private static readonly string Numpy = Path.Combine(Dir, "audio-reference", "voice.numpy.bin");

    // mtmd_greedy's ids up to and including the end of turn (106).
    private static readonly int[] ExpectedIds = [818, 2891, 3224, 573, 1061, 12801, 20117, 532, 4148, 39339, 563, 5213, 25026, 84750, 106];

    private const string ExpectedAnswer = "The country known for its diverse cultures and beautiful landscapes is **India**.";

    private static bool Available => File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(Wav) && File.Exists(Embeddings) && File.Exists(Numpy);

    private static LlmModel Load(bool gpu)
    {
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Gguf,
            Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
        }));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Audio_rows_match_libmtmd(bool gpu)
    {
        Assert.SkipUnless(Available, "gemma-4-12b-it-qat-q4_0 GGUF pair or audio references not available");
        using var model = Load(gpu);
        Assert.True(model.SupportsImages);
        Assert.True(model.SupportsAudio);
        using var audio = model.CreateAudioPrompts();
        Assert.Equal("<|audio|>", audio.Marker);
        Assert.False(audio.FlattensTurns);
        Assert.True(audio.CausalRows);
        Assert.Equal(16000, audio.SampleRate);
        Assert.Equal(3840, audio.EmbeddingWidth);

        var wav = WavFile.Read(Wav);
        Assert.Equal(75, audio.RowsFor(wav));
        var request = audio.WithAudio(new GenerationRequest { PromptTokens = model.Tokenizer.Encode("Hi" + audio.Marker + "!", false, true) }, [wav]);
        var tokens = request.PromptTokens.ToArray();
        int begin = model.Tokenizer.TokenId("<|audio>")!.Value, row = model.Tokenizer.TokenId("<|audio|>")!.Value, end = model.Tokenizer.TokenId("<audio|>")!.Value;
        int at = Array.IndexOf(tokens, begin);
        Assert.Equal(model.Tokenizer.Encode("Hi", false, true).Length + 77 + model.Tokenizer.Encode("!", false, true).Length, tokens.Length);
        Assert.All(tokens.Skip(at + 1).Take(75), t => Assert.Equal(row, t));
        Assert.Equal(end, tokens[at + 76]);
        // Causal audio rows on a decoder whose image rows look ahead: an explicit lookahead of zeros.
        Assert.Equal(tokens.Length, request.PromptLookahead.Length);
        Assert.All(request.PromptLookahead.ToArray(), l => Assert.Equal(0, l));
        var media = Assert.Single(request.PromptMedia);
        Assert.Equal((at + 1, 75), (media.Start, media.Content.Rows));

        var ours = audio.Encode([media.Content])[0];
        // GPU (#922 Metal on the M6, #1223 Vulkan and CUDA on an RTX 4090, the same on all three): 1.67e-4 from numpy (max |diff| 3.7e-3),
        // 1.36e-3 from libmtmd (its own 1.34e-3 bf16 floor). One weightless RMS norm and one projection: no accumulation over layers.
        Check(ours, Numpy, "numpy f64", gpu ? 1e-3 : 1e-4, gpu);
        // libmtmd's bf16 projection rounds the normed frames (1.34e-3 relative rms from the numpy reference, as 1.2e-3 for the image rows).
        Check(ours, Embeddings, "libmtmd", gpu ? 3e-3 : 2e-3, gpu);
    }

    private static void Check(float[] ours, string reference, string name, double bound, bool gpu)
    {
        using var file = File.OpenRead(reference);
        using var reader = new BinaryReader(file);
        Assert.Equal((75, 3840), (reader.ReadInt32(), reader.ReadInt32()));
        var expected = new float[75 * 3840];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = reader.ReadSingle();
        }

        var (maxAbs, _, rms) = Env.Compare(ours, expected);
        Console.Error.WriteLine($"Gemma 4 12B QAT audio rows ({(gpu ? "GPU" : "CPU")}) vs {name}: max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < bound, $"{name}: relative rms {rms}");
    }

    [Fact]
    public void Audio_rows_after_an_image_keep_the_image_lookahead()
    {
        Assert.SkipUnless(Available, "gemma-4-12b-it-qat-q4_0 GGUF pair or audio references not available");
        using var model = Load(false);
        using var audio = model.CreateAudioPrompts();
        var tokens = model.Tokenizer.Encode("<|image><|image|><|image|><|image|><image|>" + audio.Marker, false, true);
        var image = new PromptMedia(1, new FakeMedia(3));
        var request = audio.WithAudio(new GenerationRequest { PromptTokens = tokens, PromptMedia = [image] }, [new AudioBuffer(new float[1000], 16000, 1)]);
        Assert.Equal(5 + 2 + 2, request.PromptTokens.Length);
        Assert.Equal([0, 2, 1, 0, 0, 0, 0, 0, 0], request.PromptLookahead.ToArray());
        Assert.Equal([1, 6], request.PromptMedia.Select(m => m.Start));
    }

    private sealed class FakeMedia(int rows) : MediaContent(42, rows)
    {
        public override IMediaEncoder Encoder => throw new NotSupportedException();
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Audio_part_through_the_chat_service_matches_libmtmd(bool gpu)
    {
        Assert.SkipUnless(Available, "gemma-4-12b-it-qat-q4_0 GGUF pair or audio references not available");
        var ct = TestContext.Current.CancellationToken;
        using var model = Load(gpu);
        using var audio = model.CreateAudioPrompts();
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "gemma-4-12b-qat" }, null, audio);
        Assert.True(service.SupportsAudio);
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: [ChatPart.FromAudio(new AudioData(File.ReadAllBytes(Wav), "wav")), ChatPart.FromText("Transcribe this audio.")])],
            Sampling = SamplingOptions.Greedy, MaxTokens = 32,
        };

        var prompt = service.BuildPrompt(request);
        Assert.EndsWith("<|turn>user\n<|audio|>Transcribe this audio.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", prompt.Text);
        // libmtmd's 95 prompt rows: BOS, the text and <|audio> 75 rows <audio|>.
        Assert.Equal(95, service.CountTokens(request));

        var result = await service.Submit(request, ct).CompleteAsync(ct);
        string answer = result.Choices[0].Text ?? "";
        Console.Error.WriteLine($"Gemma 4 12B QAT audio chat ({(gpu ? "GPU" : "CPU")}): {answer}");
        Assert.Equal(ExpectedAnswer, model.Tokenizer.Decode(ExpectedIds[..^1]));
        Assert.Equal(ExpectedAnswer, answer);
    }
}
