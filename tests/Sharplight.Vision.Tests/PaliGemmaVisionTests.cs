using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// paligemma-3b-mix-224 (safetensors f32; the ungated mirror fal/paligemma-3b-mix-224 of google/paligemma-3b-mix-224) and its bf16 copy
/// (paligemma-3b-mix-224-bf16, saved by transformers from the f32 weights; the f32 files do not fit a 24 GB GPU next to the desktop) on llama.cpp's
/// moon-landing test image (moon-448x448.png, resized to 224² by the preprocessor) with PaliGemma task prompts through the imported prompt
/// template: the greedy tokens equal transformers' with <c>token_type_ids</c> (the image + prompt prefix attends bidirectionally, issue #105;
/// references from tools/paligemma_reference.py in fp32 on each checkpoint's own weights, reference-moon-*.json next to them), on the
/// single-session path and through the engine. paligemma2-3b-mix-448 (PaliGemma 2, issue #148; google's release is gated, so the bf16 copy is
/// mlx-community/paligemma2-3b-mix-448-bf16 turned back into a transformers checkpoint, the patch convolution transposed to [O, C, H, W], and
/// saved by transformers): 1024 image rows, a prefix longer than the 512 rows a CPU pass would otherwise hold, so the model must raise its rows per
/// pass (<see cref="LlmModel.PrefixPassRows"/>) for the prefix to be one block. Skipped without the files in models/hf/&lt;checkpoint&gt;
/// (docs/model-support.md section 8.3).
/// </summary>
public class PaliGemmaVisionTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("paligemma-3b-mix-224", "caption", false)]
    [InlineData("paligemma-3b-mix-224", "answer", false)]
    [InlineData("paligemma-3b-mix-224-bf16", "caption", false)]
    [InlineData("paligemma-3b-mix-224-bf16", "caption", true)]
    [InlineData("paligemma-3b-mix-224-bf16", "answer", true)]
    [InlineData("paligemma2-3b-mix-448", "caption", false)]
    [InlineData("paligemma2-3b-mix-448", "answer", false)]
    [InlineData("paligemma2-3b-mix-448", "caption", true)]
    [InlineData("paligemma2-3b-mix-448", "answer", true)]
    public async Task PaliGemma_3b_mix_matches_transformers_on_the_test_image(string checkpoint, string task, bool gpu)
    {
        string dir = Path.Combine(Home, "models/hf", checkpoint);
        string png = Path.Combine(dir, "moon-448x448.png");
        string refPath = Path.Combine(dir, $"reference-moon-{task}.json");
        Assert.SkipUnless(Directory.Exists(dir) && Directory.EnumerateFiles(dir, "*.safetensors").Any() && File.Exists(png) && File.Exists(refPath),
            $"{checkpoint}, moon-448x448.png or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(refPath));
        var r = doc.RootElement;
        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).Where(t => t != 1).ToArray();
        int imageTokens = r.GetProperty("image_tokens").GetInt32();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot!], ContextLength = imageTokens + 256 }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.True(model.BatchTokens >= imageTokens + LlmModel.PrefixTextRows, $"{model.BatchTokens} rows per pass");
        using var vision = model.CreateVisionEncoder();
        Assert.Equal(VisionParameters.PrefixImageAttention, vision.Parameters.ImageAttention);
        var image = PngCodec.Read(png);
        Assert.Equal(imageTokens, vision.Preprocess(image).TokenCount);

        // The imported template renders PaliGemmaProcessor's prompt; the generator adds <bos> itself where the tokenizer adds it (the 224 releases),
        // else the template writes it (the PaliGemma 2 tokenizer: add_bos_token false).
        string bos = model.Tokenizer.AddBos ? "" : model.Tokenizer.TokenString(model.Tokenizer.BosId!.Value)!;
        string prompt = new ChatTemplate(model.ChatTemplate!, bos, "").Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText(r.GetProperty("prompt").GetString()!)])], addGenerationPrompt: true);
        var session = MultimodalRequests.SessionGreedy(model, vision, prompt, image, greedy.Length);
        string text = model.Tokenizer.Decode(session);
        Console.Error.WriteLine($"{checkpoint} {task} ({(gpu ? "Vulkan" : "CPU")}): {text}");
        Assert.Equal(greedy, session);

        using var images = new ImagePrompts(vision, model.Tokenizer);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var request = MultimodalRequests.Request(model, images, prompt, image, greedy.Length);
        var served = await MultimodalRequests.Run(engine, [request], TestContext.Current.CancellationToken);
        Assert.Equal(greedy, served[0].Ids);
    }
}
