using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Mistral Large 4's Pixtral tower on the <c>latent_decoder</c> (#927): the tiny model of tests/Sharplight.Families.Tests/tools/mk_tiny_mistral_large4_hf.py
/// (one-layer tower, 2×2 patch merger, Mistral 3's projector; images up to 32 pixels a side) in transformers' names
/// (<c>tiny-random-mistral-large4-hf</c>), in the release's native consolidated names (<c>tiny-random-mistral-large4</c>: <c>vision_encoder.*</c> with
/// interleaved q / k rows, <c>pre_mm_projector_norm</c>, <c>patch_merger</c>, <c>vision_language_adapter</c>) and as llama.cpp's GGUF + <c>--mmproj</c> pair
/// gives transformers' image rows (<c>[IMG_BREAK]</c> rows included) and its float32 logits along its greedy ids, teacher-forced. One image is at a
/// whole number of merge units, one shrinks to the longest edge (48×30 → 32×24), one has an odd unit count (24×16: 3 + 1 + 3 rows). The GGUF pair
/// runs llama.cpp's resize rule (within 8..1024 merged tokens), so it is checked on the image neither rule changes.
/// </summary>
public class TinyMistralLarge4VisionTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string HfDir = Path.Combine(Home, "models/hf/tiny-random-mistral-large4-hf");
    private static readonly string Gguf = Path.Combine(Home, "models/gguf/tiny-random-mistral-large4-native-f32.gguf");
    private static readonly string Mmproj = Path.Combine(Home, "models/gguf/mmproj-tiny-random-mistral-large4-native-f32.gguf");

    // Tekken's image tokens (the tiny tokenizer keeps their ids).
    private const int ImageToken = 10;
    private const int ImageBreakToken = 12;

    [Theory]
    [InlineData("tiny-random-mistral-large4-hf", "sine-32x24", false)]
    [InlineData("tiny-random-mistral-large4-hf", "cos-48x30", false)]
    [InlineData("tiny-random-mistral-large4-hf", "ramp-24x16", false)]
    [InlineData("tiny-random-mistral-large4", "sine-32x24", false)]
    [InlineData("tiny-random-mistral-large4", "cos-48x30", false)]
    [InlineData("tiny-random-mistral-large4", "ramp-24x16", false)]
    [InlineData("gguf", "sine-32x24", false)]
    [InlineData("tiny-random-mistral-large4-hf", "sine-32x24", true)]
    [InlineData("tiny-random-mistral-large4", "cos-48x30", true)]
    [InlineData("gguf", "sine-32x24", true)]
    public void Image_matches_transformers(string form, string image, bool gpu)
    {
        string png = Path.Combine(HfDir, image + ".png");
        string refJson = Path.Combine(HfDir, $"reference-{image}.json");
        string refBin = Path.Combine(HfDir, $"reference-{image}.bin");
        bool gguf = form == "gguf";
        string source = gguf ? Gguf : Path.Combine(Home, "models/hf", form);
        Assert.SkipUnless(File.Exists(png) && File.Exists(refJson) && File.Exists(refBin) && (gguf ? File.Exists(Gguf) && File.Exists(Mmproj) : File.Exists(Path.Combine(source, "config.json"))),
            $"{source} or the image references not present (tools/mk_tiny_mistral_large4_hf.py)");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(refJson));
        var r = doc.RootElement;
        int[] promptIds = [.. r.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32())];
        int[] ids = [.. r.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())];
        float[][] logits = [.. r.GetProperty("logits").EnumerateArray().Select(l => l.EnumerateArray().Select(e => e.GetSingle()).ToArray())];

        var options = new LlmLoadOptions { ModelPath = source, Devices = [slot!], ContextLength = 128, MaxBatchTokens = 64, KvCacheType = Sharplight.Tensors.DataType.F32 };
        if (gguf)
        {
            options.Auxiliary[AuxiliaryRoles.Mmproj] = Mmproj;
        }

        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, options, cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal("latent_decoder", model.Definition.Architecture);
        Assert.True(model.Definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph));
        using var vision = model.CreateVisionEncoder();
        var input = PngCodec.Read(png);
        var pre = vision.Preprocess(input);
        Assert.Equal(r.GetProperty("image_rows").GetInt32(), pre.TokenCount);

        var embeddings = vision.EncodeToArray(pre);
        var expected = Read(refBin, pre.TokenCount, vision.EmbeddingSize);
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        string what = $"{form} {image} ({(gpu ? TestGpu.ProviderName : "CPU")})";
        Console.Error.WriteLine($"{what}: image rows max |diff| {maxAbs:E2} of range {expected.Max(MathF.Abs):F2}, relative rms {rms:E2}");
        Assert.True(rms < (gpu ? 1e-2 : 1e-3), $"{what}: image rows relative rms {rms}");
        if (gguf)
        {
            // The pair's text GGUF has llama.cpp's placeholder vocabulary (no image tokens; its text model is MistralLarge4ImportTests' business).
            // On the CPU the mmproj's tower gives the HF import's rows bit for bit (the weights are equal, MistralLarge4ImportTests).
            if (gpu)
            {
                return;
            }

            using var hf = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = HfDir, Devices = [slot!], ContextLength = 128 }, cancellationToken: TestContext.Current.CancellationToken));
            using var hfVision = hf.CreateVisionEncoder();
            Assert.Equal(hfVision.EncodeToArray(hfVision.Preprocess(input)), embeddings);
            return;
        }

        // The prompt as the processor expands it: [IMG] × columns + [IMG_BREAK] per row, [IMG_END] after the last.
        var mm = vision.Multimodal!;
        var context = new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [var id] ? id : null)
        {
            EncodeText = t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: false),
        };
        string prompt = r.GetProperty("prompt_text").GetString()!;
        var tokens = model.Tokenizer.Encode(vision.Parameters.WithImageTokens(prompt), addSpecial: false, parseSpecial: true);
        var assembled = mm.Assemble(context, tokens, [pre], 0);
        Assert.Equal(promptIds.Length, assembled.Length);
        for (int i = 0; i < promptIds.Length; i++)
        {
            Assert.Equal(promptIds[i] is ImageToken or ImageBreakToken, assembled.ImageIndex[i] >= 0);
            if (assembled.ImageIndex[i] < 0)
            {
                Assert.Equal(promptIds[i], assembled.Tokens[i]);
            }
        }

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        double tolerance = gpu ? 2e-2 : 2e-3;
        Check(logits[0], session.Process(assembled, [embeddings]), tolerance, $"{what}: prompt");
        for (int i = 0; i + 1 < ids.Length; i++)
        {
            Check(logits[i + 1], session.Process([ids[i]]), tolerance, $"{what}: step {i + 1}");
        }
    }

    private static void Check(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = 0;
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }

        Assert.True(worst <= tolerance * scale, $"{what}: logits differ from transformers by {worst:G4} (largest reference logit {scale:G4})");
    }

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
