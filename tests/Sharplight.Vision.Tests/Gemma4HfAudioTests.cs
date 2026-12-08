using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The Gemma 4 audio towers read from Hugging Face safetensors (#2154, Gemma4AudioHfMapping) on whisper.cpp's 11-s <c>jfk.wav</c>:
/// google/gemma-4-E4B-it (the <c>gemma4-conformer</c> tower, llama.cpp's <c>gemma4a</c>) and google/gemma-4-12B-it (the encoder-free
/// <c>waveform-frames</c> tower, <c>gemma4ua</c>) against transformers (tests/Sharplight.Families.Tests/tools/gemma4_hf_audio_reference.py, float32
/// activations on the bf16 weights: <c>reference-jfk.bin</c> / <c>.json</c> next to the checkpoint), and E4B against the mmproj path on the same
/// weights (unsloth/gemma-4-E4B-it-GGUF <c>mmproj-F32.gguf</c> in models/gguf/gemma-4-E4B-it-unsloth): the same <c>{arch}.audio.*</c> keys and the
/// same rows; 12B against Google's gemma4ua mmproj (models/gguf/gemma-4-12b-it-qat or gemma-4-12b-it-qat-q4_0): the same keys. Skipped without ~/models/hf/gemma-4-E4B-it /
/// gemma-4-12B-it, their <c>jfk.wav</c> and references (artifact <c>references/gemma-4-hf-audio-jfk-issue-2154.tar.gz</c>, extract into ~/models)
/// or the mmproj files.
/// </summary>
public class Gemma4HfAudioTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("gemma-4-E4B-it", false, 3e-2)]
    [InlineData("gemma-4-E4B-it", true, 3e-2)]
    [InlineData("gemma-4-12B-it", false, 1e-5)]
    [InlineData("gemma-4-12B-it", true, 2e-3)]
    public void Gemma4_hf_audio_tower_matches_transformers(string name, bool gpu, double limit)
    {
        string dir = Path.Combine(Home, "models/hf", name);
        string wav = Path.Combine(dir, "jfk.wav");
        string reference = Path.Combine(dir, "reference-jfk.bin");
        Assert.SkipUnless(ModelFiles.HasWeights(dir) && File.Exists(wav) && File.Exists(reference), $"{name}, jfk.wav or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot!], ContextLength = 512 },
            cancellationToken: TestContext.Current.CancellationToken));
        Assert.True(model.SupportsAudio);
        using var audio = model.CreateAudioPrompts();
        Assert.Equal("<|audio|>", audio.Marker);
        Assert.True(audio.CausalRows);
        Assert.Equal(16000, audio.SampleRate);

        var recording = WavFile.Read(wav);
        var expected = Read(reference, out int rows, out int width);
        Assert.Equal(width, audio.EmbeddingWidth);
        Assert.Equal(rows, audio.RowsFor(recording));
        var ours = Encode(model, audio, recording);
        var (maxAbs, _, rms) = Env.Compare(ours, expected);
        Console.Error.WriteLine($"{name} HF audio tower ({(gpu ? TestGpu.ProviderName : "CPU")}) vs transformers: max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        // E4B: 2.57e-2 on CPU and Vulkan (fedora-blackwell). That is the log-mel front end, not the tower: libmtmd's rows of the same
        // recording (Gemma4E4bAudioTests' jfk.embeddings.bin), which these match, differ from transformers' by the same 2.57e-2, worst in the first
        // rows (transformers' feature extractor pads the waveform semicausally; Gemma4AudioFeatures follows llama.cpp). The mapping itself is
        // checked against the mmproj tower below (1.3e-6). 12B (no front end beyond framing): 4.3e-7 on the CPU, 1.6e-4 on Vulkan.
        Assert.True(rms < limit, $"relative rms {rms}");
    }

    [Theory]
    [InlineData("gemma-4-E4B-it", "gemma-4-E4B-it-unsloth/mmproj-F32.gguf", true)]
    [InlineData("gemma-4-12B-it", "gemma-4-12b-it-qat/mmproj-gemma-4-12b-it-qat-q4_0.gguf", false)]
    public void Gemma4_hf_audio_tower_equals_the_mmproj_tower(string name, string mmproj, bool sameWeights)
    {
        string dir = Path.Combine(Home, "models/hf", name);
        string wav = Path.Combine(dir, "jfk.wav");
        // Gemma4HfVisionTests' location of Google's 12B mmproj, or the folder named after the GGUF (fedora-blackwell).
        string projector = new[] { mmproj, mmproj.Replace("-qat/", "-qat-q4_0/", StringComparison.Ordinal) }
            .Select(p => Path.Combine(Home, "models/gguf", p)).FirstOrDefault(File.Exists) ?? Path.Combine(Home, "models/gguf", mmproj);
        Assert.SkipUnless(ModelFiles.HasWeights(dir) && File.Exists(wav) && File.Exists(projector), $"{name}, jfk.wav or {mmproj} not available");
        using var hf = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [Env.Cpu()], ContextLength = 512 },
            cancellationToken: TestContext.Current.CancellationToken));
        using var gguf = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = dir, Devices = [Env.Cpu()], ContextLength = 512, Auxiliary = { [AuxiliaryRoles.Mmproj] = projector },
        }, cancellationToken: TestContext.Current.CancellationToken));

        // The same {arch}.audio.* keys and values (the mmproj's replace the checkpoint's own in the second model).
        string prefix = hf.Definition.Architecture + ".audio.";
        var expected = gguf.Definition.SourceMetadata.Where(p => p.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(StringComparer.Ordinal);
        var actual = hf.Definition.SourceMetadata.Where(p => p.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(StringComparer.Ordinal);
        Assert.NotEmpty(expected);
        Assert.Equal(expected.Keys.Order(StringComparer.Ordinal), actual.Keys.Order(StringComparer.Ordinal));
        foreach (var (key, value) in expected)
        {
            Assert.True(Equals(value, actual[key]), $"{key}: mmproj {value}, HF {actual[key]}");
        }

        using var fromHf = hf.CreateAudioPrompts();
        using var fromMmproj = gguf.CreateAudioPrompts();
        var recording = WavFile.Read(wav);
        Assert.Equal(fromMmproj.EmbeddingWidth, fromHf.EmbeddingWidth);
        Assert.Equal(fromMmproj.RowsFor(recording), fromHf.RowsFor(recording));
        if (!sameWeights)
        {
            // Google's 12B QAT mmproj holds its own (quantization-aware trained) projection.
            return;
        }

        var a = Encode(hf, fromHf, recording);
        var b = Encode(gguf, fromMmproj, recording);
        var (maxAbs, _, rms) = Env.Compare(a, b);
        Console.Error.WriteLine($"{name} HF audio tower vs {mmproj}: max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < 1e-3, $"relative rms {rms}");
    }

    private static float[] Encode(LlmModel model, AudioPrompts audio, AudioBuffer recording)
    {
        var request = audio.WithAudio(new GenerationRequest { PromptTokens = model.Tokenizer.Encode(audio.Marker, false, true) }, [recording]);
        var media = Assert.Single(request.PromptMedia);
        return audio.Encode([media.Content])[0];
    }

    // int32 rows, int32 width, rows × width float32.
    private static float[] Read(string path, out int rows, out int width)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        rows = reader.ReadInt32();
        width = reader.ReadInt32();
        var values = new float[rows * width];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = reader.ReadSingle();
        }

        return values;
    }
}
