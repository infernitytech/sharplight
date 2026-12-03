using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Ministral-3-3B-Instruct-2512 (mistralai/Ministral-3-3B-Instruct-2512-GGUF: Q8_0 text model and the BF16 <c>pixtral</c> mmproj with the 2×2 patch
/// merger) on llama.cpp's moon-landing test image resized to 644×476 (a multiple of patch 14 · merge 2, so neither side resizes or pads), through the
/// model's chat template with its default system prompt: 64 greedy tokens against llama-mtmd-cli (llama.cpp HEAD b12798, CPU,
/// <c>--temp 0 -n 64 --jinja</c>). Skipped without the files (moon-644x476.png next to the GGUFs; see docs/model-support.md section 7).
/// </summary>
public class MinistralVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/Ministral-3-3B-Instruct-2512");

    // llama-mtmd-cli's 64 tokens (its output starts with the newline it prints before the answer).
    private const string LlamaCpp = "This image is a front page of *The New York Times* from July 21, 1969.\n\nThe headline reads: **\"MEN WALK ON MOON\"**, followed by a subheadline: **\"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Ministral_3_3b_describes_the_test_image_like_llama_cpp(bool gpu)
    {
        string gguf = Path.Combine(Dir, "Ministral-3-3B-Instruct-2512-Q8_0.gguf");
        string mmproj = Path.Combine(Dir, "Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf");
        string png = Path.Combine(Dir, "moon-644x476.png");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), "Ministral-3-3B-Instruct-2512 GGUF, mmproj or moon-644x476.png not available");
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
        // 23 × 17 merged tokens plus 16 [IMG_BREAK] rows.
        Assert.Equal(23 * 17 + 16, pre.TokenCount);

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
        Console.Error.WriteLine($"Ministral 3 3B ({(gpu ? "Vulkan" : "CPU")}): {text.ReplaceLineEndings(" ")}");
        Assert.Equal(LlamaCpp, text);
    }
}
