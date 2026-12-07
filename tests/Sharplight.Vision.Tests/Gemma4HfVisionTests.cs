using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The Gemma 4 image tower read from Hugging Face safetensors (#2136, Gemma4VisionHfMapping) on llama.cpp's moon-landing image at 912×672 (266 rows):
/// google/gemma-4-E4B-it (the <c>gemma4v</c> form: clamped linears, no standardization) and google/gemma-4-12B-it (the encoder-free <c>gemma4uv</c>
/// form) against transformers (tests/Sharplight.Families.Tests/tools/gemma4_hf_vision_reference.py, float32 activations on the bf16 weights:
/// <c>reference-moon-912x672.bin</c> / <c>.json</c> next to the checkpoint), and E4B against the mmproj path on the same weights
/// (unsloth/gemma-4-E4B-it-GGUF <c>mmproj-F32.gguf</c> in models/gguf/gemma-4-E4B-it-unsloth, converted from the same checkpoint): the same vision
/// parameters and the same embeddings; 12B against Google's gemma4uv mmproj (gemma-4-12B-it-qat-q4_0-gguf, models/gguf/gemma-4-12b-it-qat): the same
/// parameters. Skipped without ~/models/hf/gemma-4-E4B-it / gemma-4-12B-it, their <c>moon-912x672.png</c> and references (artifact
/// <c>references/gemma-4-hf-vision-moon-issue-2136.tar.gz</c>, extract into ~/models) or the mmproj files.
/// </summary>
public class Gemma4HfVisionTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("gemma-4-E4B-it", false, false)]
    [InlineData("gemma-4-E4B-it", true, false)]
    [InlineData("gemma-4-12B-it", false, true)]
    [InlineData("gemma-4-12B-it", true, true)]
    public void Gemma4_hf_tower_matches_transformers(string name, bool gpu, bool unified)
    {
        string dir = Path.Combine(Home, "models/hf", name);
        string png = Path.Combine(dir, "moon-912x672.png");
        string reference = Path.Combine(dir, "reference-moon-912x672.bin");
        Assert.SkipUnless(ModelFiles.HasWeights(dir) && File.Exists(png) && File.Exists(reference), $"{name}, moon-912x672.png or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot!], ContextLength = 512 },
            cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        Assert.Equal(unified ? 0 : 16, vision.Parameters.LayerCount);
        var pre = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal(266, pre.TokenCount);
        var embeddings = vision.EncodeToArray(pre);
        var expected = Read(reference, pre.TokenCount, vision.EmbeddingSize);
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"{name} HF tower ({(gpu ? TestGpu.ProviderName : "CPU")}) vs transformers: max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < (gpu ? 1.5e-2 : 2e-3), $"relative rms {rms}");
    }

    [Theory]
    [InlineData("gemma-4-E4B-it", "gemma-4-E4B-it-unsloth/mmproj-F32.gguf", true)]
    [InlineData("gemma-4-12B-it", "gemma-4-12b-it-qat/mmproj-gemma-4-12b-it-qat-q4_0.gguf", false)]
    public void Gemma4_hf_tower_equals_the_mmproj_tower(string name, string mmproj, bool sameWeights)
    {
        string dir = Path.Combine(Home, "models/hf", name);
        string png = Path.Combine(dir, "moon-912x672.png");
        string projector = Path.Combine(Home, "models/gguf", mmproj);
        Assert.SkipUnless(ModelFiles.HasWeights(dir) && File.Exists(png) && File.Exists(projector), $"{name}, moon-912x672.png or {mmproj} not available");
        using var hf = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [Env.Cpu()], ContextLength = 512 },
            cancellationToken: TestContext.Current.CancellationToken));
        using var gguf = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = dir, Devices = [Env.Cpu()], ContextLength = 512, Auxiliary = { [AuxiliaryRoles.Mmproj] = projector },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var fromHf = hf.CreateVisionEncoder();
        using var fromMmproj = gguf.CreateVisionEncoder();

        // The same canonical parameters (the mmproj's audio half aside, which the vision parameters do not hold).
        var expected = new Dictionary<string, object>(StringComparer.Ordinal);
        var actual = new Dictionary<string, object>(StringComparer.Ordinal);
        fromMmproj.Parameters.WriteProperties(expected);
        fromHf.Parameters.WriteProperties(actual);
        Assert.Equal(expected.Keys.Order(StringComparer.Ordinal), actual.Keys.Order(StringComparer.Ordinal));
        foreach (var (key, value) in expected)
        {
            Assert.True(Same(value, actual[key]), $"{key}: mmproj {Format(value)}, HF {Format(actual[key])}");
        }

        if (!sameWeights)
        {
            // Google's 12B QAT mmproj holds the bf16 checkpoint's embedder, but its own (quantization-aware trained) input projection.
            return;
        }

        var image = PngCodec.Read(png);
        var a = fromHf.EncodeToArray(fromHf.Preprocess(image));
        var b = fromMmproj.EncodeToArray(fromMmproj.Preprocess(image));
        var (maxAbs, _, rms) = Env.Compare(a, b);
        Console.Error.WriteLine($"{name} HF tower vs {mmproj}: max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < 1e-3, $"relative rms {rms}");
    }

    private static bool Same(object a, object b) => (a, b) switch
    {
        (System.Collections.IEnumerable x, System.Collections.IEnumerable y) when a is not string => x.Cast<object>().SequenceEqual(y.Cast<object>()),
        _ => Equals(a, b),
    };

    private static string Format(object v) => v is System.Collections.IEnumerable e and not string ? "[" + string.Join(", ", e.Cast<object>()) + "]" : $"{v}";

    // int32 rows, int32 width, rows × width float32.
    private static float[] Read(string path, int rows, int width)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        Assert.Equal((rows, width), (reader.ReadInt32(), reader.ReadInt32()));
        var values = new float[rows * width];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = reader.ReadSingle();
        }

        return values;
    }
}
