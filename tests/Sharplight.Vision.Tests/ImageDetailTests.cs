using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Per-request image token budgets (#2115): <see cref="ImageData.Detail"/> / <see cref="ImageData.MaxTokens"/> scale an image of a chat request down within
/// the vision encoder's compiled bound (<see cref="LlmLoadOptions.ImageTokens"/>), <see cref="ModelServiceOptions.DefaultImageTokens"/> is the budget of
/// <see cref="ImageDetail.Auto"/>. The tiny Qwen2.5-VL checkpoint of <see cref="TinyQwenVlVideoTests"/> (28 pixels per token side) on the CPU.
/// </summary>
public class ImageDetailTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/tiny-random-qwen2-5-vl-wide");

    private static byte[] Png(int w, int h)
    {
        var rgb = new byte[w * h * 3];
        var rng = new Random(7);
        rng.NextBytes(rgb);
        using var png = PngCodec.Encode(new RgbImage(w, h, rgb));
        return png.Span.ToArray();
    }

    [Fact]
    public async Task Detail_and_max_tokens_bound_the_image_rows_within_the_compiled_bound()
    {
        string template = Path.Combine(Dir, "reference-video/chat_template.jinja");
        Assert.SkipUnless(File.Exists(Path.Combine(Dir, "model.safetensors")) && File.Exists(template), "tiny-random-qwen2-5-vl-wide not available");
        var ct = TestContext.Current.CancellationToken;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Dir, Devices = [Env.Cpu()], ContextLength = 1024, ImageTokens = new ImageTokenLimits(null, 512),
        }, ct));
        using var images = new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true);
        Assert.Equal(512, images.Encoder.MaxImageTokens);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions
        {
            ModelName = "tiny", ChatTemplate = File.ReadAllText(template), DefaultImageTokens = 64, LowDetailImageTokens = 16,
        }, images);

        // 640 x 480: 23 x 17 = 391 tokens in full (within the compiled 512).
        byte[] png = Png(640, 480);
        ChatRequest Ask(ImageData image) => new()
        {
            Messages = [new ChatTurn("user", Parts: [ChatPart.FromImage(image), ChatPart.FromText("What is it?")])],
            Sampling = SamplingOptions.Greedy,
            MaxTokens = 2,
        };
        int Rows(ImageData image)
        {
            var prompt = service.BuildPrompt(Ask(image));
            var request = images.WithImages(new GenerationRequest { PromptTokens = prompt.Tokens }, prompt.Images, imageTokens: prompt.ImageTokens);
            Assert.Equal(request.PromptTokens.Length, service.CountTokens(Ask(image)));
            return request.PromptMedia.Sum(m => m.Content.Rows);
        }

        var plain = new ImageData(png, "image/png", null);
        Assert.Equal(391, Rows(plain with { Detail = ImageDetail.High }));
        Assert.InRange(Rows(plain), 40, 64);
        Assert.InRange(Rows(plain with { Detail = ImageDetail.Low }), 9, 16);
        // MaxTokens wins over the detail level; a budget above the compiled bound is the bound.
        Assert.InRange(Rows(plain with { MaxTokens = 128, Detail = ImageDetail.High }), 100, 128);
        Assert.Equal(391, Rows(plain with { MaxTokens = 4096 }));
        // Larger than the compiled bound: High scales it to the bound.
        Assert.InRange(Rows(new ImageData(Png(1280, 960), "image/png", null) { Detail = ImageDetail.High }), 400, 512);

        // The encoder runs on the smaller image (a generation, not only the prompt layout).
        var result = await service.Submit(Ask(plain with { Detail = ImageDetail.Low }), ct).CompleteAsync(ct);
        Assert.NotNull(result);
        var bad = Assert.Throws<EngineException>(() => service.CountTokens(Ask(plain with { MaxTokens = 0 })));
        Assert.Equal("invalid_request", bad.Code);
    }
}
