using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Google's gemma-4-12B-it-qat-q4_0-gguf (<c>gemma-4-12b-it-qat-q4_0.gguf</c> and <c>mmproj-gemma-4-12b-it-qat-q4_0.gguf</c>, the encoder-free
/// <c>gemma4uv</c> projector, issue #867) on llama.cpp's moon-landing test image resized with Pillow bicubic to 912×672 (19×14 = 266 patches of 48
/// pixels, a fixed point of the 280-token fit). The tower's embeddings against a float64 numpy port of llama.cpp's graph on the mmproj's weights
/// (tools/gemma4uv_reference.py: <c>numpy-moon-912x672.bin</c>) and against libmtmd (tests/Sharplight.Families.Tests/tools/mtmd_image_embeddings.c,
/// llama.cpp b11177, CPU: <c>reference-moon-912x672.bin</c>; its bf16 projection rounds the activations, 1.2e-3 relative rms from the numpy
/// reference), and 48 greedy tokens of the chat-template prompt against libmtmd's (mtmd_greedy.c on <c>&lt;|turn&gt;user\n&lt;__media__&gt;Describe
/// this image.&lt;turn|&gt;\n&lt;|turn&gt;model\n&lt;|channel&gt;thought\n&lt;channel|&gt;</c>, 285 prompt rows on both). Skipped without the files in
/// models/gguf/gemma-4-12b-it-qat-q4_0 (see docs/model-support.md section 8.3).
/// </summary>
public class Gemma4UnifiedVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/gemma-4-12b-it-qat-q4_0");
    private static readonly string Gguf = Path.Combine(Dir, "gemma-4-12b-it-qat-q4_0.gguf");
    private static readonly string Mmproj = Path.Combine(Dir, "mmproj-gemma-4-12b-it-qat-q4_0.gguf");
    private static readonly string Png = Path.Combine(Dir, "moon-912x672.png");

    // mtmd_greedy's 48 tokens (llama.cpp b11177, CPU).
    private const string Expected = "A black and white photograph shows a front page of The New York Times from July 21, 1969. The headline reads \"MEN WALK ON MOON\" in large, bold letters. Below that, a subheadline";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_12b_qat_tower_matches_libmtmd(bool gpu)
    {
        string numpy = Path.Combine(Dir, "numpy-moon-912x672.bin");
        string llamaCpp = Path.Combine(Dir, "reference-moon-912x672.bin");
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(Png) && File.Exists(numpy) && File.Exists(llamaCpp),
            "gemma-4-12b-it-qat-q4_0 GGUF, mmproj, test image or references not available");
        using var model = Load(gpu);
        using var vision = model.CreateVisionEncoder();
        Assert.Equal(VisionParameters.SlidingBidirectionalImageAttention, vision.Parameters.ImageAttention);
        var pre = vision.Preprocess(PngCodec.Read(Png));
        Assert.Equal(266, pre.TokenCount);
        var embeddings = vision.Encode(pre);
        Check(embeddings, pre.TokenCount, vision.EmbeddingSize, numpy, "numpy f64", gpu ? 5e-3 : 1e-4, gpu);
        Check(embeddings, pre.TokenCount, vision.EmbeddingSize, llamaCpp, "libmtmd", gpu ? 6e-3 : 2e-3, gpu);
    }

    private static void Check(float[] embeddings, int tokens, int width, string reference, string name, double bound, bool gpu)
    {
        using var file = File.OpenRead(reference);
        using var reader = new BinaryReader(file);
        int rows = reader.ReadInt32();
        Assert.Equal((tokens, width), (rows, reader.ReadInt32()));
        var expected = new float[rows * width];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = reader.ReadSingle();
        }

        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"Gemma 4 12B QAT tower ({(gpu ? "GPU" : "CPU")}) vs {name}: {rows} rows, max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < bound, $"{name}: relative rms {rms}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_12b_qat_describes_the_test_image_like_llama_cpp(bool gpu)
    {
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(Png), "gemma-4-12b-it-qat-q4_0 GGUF, mmproj or moon-912x672.png not available");
        using var model = Load(gpu);
        using var vision = model.CreateVisionEncoder();
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        Assert.EndsWith("<|turn>user\n<|image|>Describe this image.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", prompt);
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [PngCodec.Read(Png)], new TextGenerationOptions { MaxNewTokens = 48, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"Gemma 4 12B QAT ({(gpu ? "GPU" : "CPU")}): {text.ReplaceLineEndings(" ")}");
        Assert.Equal(Expected, text);
    }

    private static LlmModel Load(bool gpu)
    {
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return LlmModel.Load(TestHost.Loader, Gguf, new LlmLoadOptions
        {
            Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
        });
    }
}
