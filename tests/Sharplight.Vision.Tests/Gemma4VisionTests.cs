using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// gemma-4-26B-A4B-it (unsloth/gemma-4-26B-A4B-it-GGUF: UD-Q4_K_S text model, mmproj-F16, the <c>gemma4v</c> projector) on llama.cpp's
/// moon-landing test image resized with Pillow bicubic to 912×672 (19×14 = 266 tokens, a fixed point of the processor's 280-token fit, so neither
/// side resizes again), through the GGUF's chat template: 64 greedy tokens against llama-mtmd-cli (llama.cpp HEAD ed2153e70, CPU,
/// <c>--temp 0 -n 64 --jinja --image-max-tokens 280</c>; llama.cpp's own limit for Gemma 4 is 1120 tokens, the processor's 280). The model's image
/// rows attend to each other in the sliding-window layers (mmproj width 2816, <see cref="VisionParameters.SlidingBidirectionalImageAttention"/>,
/// issue #104), as llama.cpp's non-causal image batch with <c>LLAMA_NON_CAUSAL_TYPE_SWA_ONLY</c>. Skipped without the files in
/// models/gguf/gemma-4-26B-A4B-it (see docs/model-support.md section 8.3).
/// </summary>
public class Gemma4VisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/gemma-4-26B-A4B-it");

    // llama-mtmd-cli's 64 tokens.
    private const string Expected = "A high-angle, full shot shows a single, aged, and slightly yellowed copy of The New York Times newspaper from Monday, July 21, 1969. The newspaper is laid flat on a light-colored, textured surface. The headline, in large, bold, black, all-";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_26b_describes_the_test_image_like_llama_cpp(bool gpu)
    {
        string gguf = Path.Combine(Dir, "gemma-4-26B-A4B-it-UD-Q4_K_S.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-F16.gguf");
        string png = Path.Combine(Dir, "moon-912x672.png");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), "gemma-4-26B-A4B-it GGUF, mmproj or moon-912x672.png not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            // No ImageTokens: the default is the processor's 280-token budget (max_pixels), not the encoder's 1024 (#145).
            Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        Assert.Equal(VisionParameters.SlidingBidirectionalImageAttention, vision.Parameters.ImageAttention);
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        Assert.Equal(266, pre.TokenCount);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // llama-mtmd-cli puts its media marker before the prompt text.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"Gemma 4 26B-A4B ({(gpu ? "Vulkan" : "CPU")}): {text.ReplaceLineEndings(" ")}");
        Assert.Equal(Expected, text);
    }
}
