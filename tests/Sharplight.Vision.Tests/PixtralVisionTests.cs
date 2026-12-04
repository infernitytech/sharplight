using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Pixtral-12B (ggml-org/pixtral-12b-GGUF: Q4_K_M text model and the F16 <c>pixtral</c> mmproj: patch 16, no patch merger, the LLaVA projector) on
/// llama.cpp's moon-landing test image resized to 512×384 (a multiple of patch 16 within 1024 tokens, so llama.cpp does not resize it), through the
/// model's chat template: 64 greedy tokens against llama-mtmd-cli (llama.cpp HEAD 15fcfc735, CPU, <c>--temp 0 -n 64 --jinja -c 4096</c>). Skipped
/// without the files (moon-512x384.png next to the GGUFs in ~/models/gguf/pixtral-12b; see docs/model-support.md section 7).
/// </summary>
public class PixtralVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/pixtral-12b");

    // llama-mtmd-cli's 64 tokens (without the newline it prints before the answer).
    private const string LlamaCpp = "The image is a front page of \"The New York Times\" dated Monday, July 21, 1969. The headline reads \"MEN WALK ON MOON,\" indicating a significant event related to space exploration. Below the main headline, there are subheadings that provide more details:";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Pixtral_12b_describes_the_test_image_like_llama_cpp(bool gpu)
    {
        string gguf = Path.Combine(Dir, "pixtral-12b-Q4_K_M.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-pixtral-12b-f16.gguf");
        string png = Path.Combine(Dir, "moon-512x384.png");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), "pixtral-12b GGUF, mmproj or moon-512x384.png not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        // 32 × 24 patches (no merge) plus 23 [IMG_BREAK] rows.
        Assert.Equal(32 * 24 + 23, pre.TokenCount);
        string reference = Path.Combine(Dir, "reference-moon-512x384.bin");
        if (File.Exists(reference))
        {
            var embeddings = vision.EncodeToArray(pre);
            var expected = Read(reference, pre.TokenCount, vision.EmbeddingSize);
            var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
            Console.Error.WriteLine($"Pixtral 12B ({(gpu ? "Vulkan" : "CPU")}) vs libmtmd: max |diff| {maxAbs:E2} of range {expected.Max(MathF.Abs):F2}, relative rms {rms:E2}");
        }

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")])], addGenerationPrompt: true);
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"Pixtral 12B ({(gpu ? "Vulkan" : "CPU")}): {text.ReplaceLineEndings(" ")}");
        Assert.Equal(LlamaCpp, text.TrimEnd());
    }

    // int32 rows, int32 width, rows × width float32 (tests/Sharplight.Families.Tests/tools/mtmd_image_embeddings.c).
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
