using System.Diagnostics;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Vision task clients prepared at load (#1522, <see cref="TaskLoadOptions.WarmUp"/>): <see cref="TaskClientProvider.CreateAsync{TClient}"/> runs one small
/// grey image through the client (the upscaler at its default tile window, PaddleOCR's recognizer at its configured line width), so a first request at
/// the default size compiles nothing (the model's <see cref="TaskModel.LoadStatistics"/> stay as the preparation left them). Prints create + prepare, first
/// and warm request times (the #1522 measurement; <c>SHARPLIGHT_TASK_WARMUP=0</c> gives the unprepared numbers, and the assertions of the lazily compiling
/// clients then fail). <c>gpu</c> is the GPU under test (<see cref="Env.Vulkan"/>, <c>SHARPLIGHT_TEST_PROVIDER</c>). Skipped when a model is missing.
/// </summary>
public sealed class WarmUpTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>The client kinds, their checkpoints (under <c>~/models</c>; the first folder that exists) and devices.</summary>
    public static TheoryData<string, string, string> Cases() => new()
    {
        { "upscale", "vision/realesrgan-x4plus/RealESRGAN_x4plus.pth", "gpu" },
        { "depth", "vision/depth-anything-v2-small", "cpu" },
        { "depth", "vision/depth-anything-v2-small", "gpu" },
        { "classify", "vision/dinat-mini-in1k-224", "gpu" },
        { "detect", "vision/yolos-tiny", "cpu" },
        { "detect", "vision/yolos-tiny", "gpu" },
        { "semantic", "vision/segformer-b0-finetuned-ade-512-512", "cpu" },
        { "semantic", "vision/segformer-b0-finetuned-ade-512-512", "gpu" },
        { "universal", "vision/oneformer-ade20k-swin-tiny", "gpu" },
        { "sam", "vision/sam2.1-hiera-tiny", "gpu" },
        { "ocr", "vision/PP-OCRv5_mobile_rec_safetensors", "cpu" },
        { "ocr", "vision/PP-OCRv5_mobile_rec_safetensors", "gpu" },
        { "ocr", "vision-r10/glm-ocr", "gpu" },
    };

    /// <summary>The first request at the default size after a prepared load adds no compile work to the model's load statistics.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task FirstRequestCompilesNothing(string kind, string relative, string device)
    {
        string path = Path.Combine(Home, "models", relative);
        Assert.SkipUnless(File.Exists(path) || ModelFiles.HasWeights(path), $"{path} missing");
        var slot = device == "cpu" ? Env.Cpu() : Env.Vulkan();
        Assert.SkipWhen(slot is null, "no GPU");
        var ct = TestContext.Current.CancellationToken;
        using var model = await TaskModel.LoadAsync(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [slot!], ContextLength = 1024 }, ct);
        var provider = new TaskClientProvider([.. Env.TaskFactories()]);
        var page = Env.Shapes();
        // A text line within the recognizer's configured width (PP-OCRv5: 48 x 320; this one resizes to 48 x 240). Wider lines compile their own width.
        var line = Grow(page, 200, 40);
        var stopwatch = Stopwatch.StartNew();
        (ITaskClient client, Func<Task> request) = kind switch
        {
            // Larger than one 192-pixel tile: runs as windows of the default tile size plus padding.
            "upscale" => Wrap(await provider.CreateAsync<IImageUpscaler>(model, ct), async c =>
            {
                using var image = await c.UpscaleAsync(Grow(page, 400, 300), cancellationToken: ct);
            }),
            "depth" => Wrap(await provider.CreateAsync<IDepthEstimator>(model, ct), async c =>
            {
                using var depth = await c.EstimateAsync(page, null, ct);
            }),
            "classify" => Wrap(await provider.CreateAsync<IImageClassifier>(model, ct), c => c.ClassifyAsync(page, null, ct)),
            "detect" => Wrap(await provider.CreateAsync<IObjectDetector>(model, ct), async c =>
            {
                using var result = await c.DetectAsync(page, null, ct);
            }),
            "semantic" => Wrap(await provider.CreateAsync<ISemanticSegmenter>(model, ct), async c =>
            {
                using var result = await c.SegmentAsync(page, null, ct);
            }),
            // Semantic requests (the kind's interface, what hosts create); instance / panoptic requests still compile the query graph.
            "universal" => Wrap(await provider.CreateAsync<IUniversalSegmenter>(model, ct), async c =>
            {
                using var result = await c.SegmentAsync(page, null, ct);
            }),
            "sam" => Wrap(await provider.CreateAsync<IPromptableSegmenter>(model, ct), async c =>
            {
                using var result = await c.SegmentAsync(page, SegmentationPrompt.FromPoint(160, 160), null, ct);
            }),
            "ocr" => Wrap(await provider.CreateAsync<ITextRecognizer>(model, ct),
                c => c.RecognizeAsync(relative.Contains("PP-OCR", StringComparison.Ordinal) ? line : page, new TextRecognitionOptions { MaxTokens = 8 }, ct)),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        using var owned = client;
        var prepareTime = stopwatch.Elapsed;
        var prepared = model.LoadStatistics;
        stopwatch.Restart();
        await request();
        var firstTime = stopwatch.Elapsed;
        var after = model.LoadStatistics;
        stopwatch.Restart();
        await request();
        var warmTime = stopwatch.Elapsed;

        TestContext.Current.TestOutputHelper?.WriteLine(
            $"{kind} {relative} {device}: create + prepare {prepareTime.TotalMilliseconds:F0} ms, first request {firstTime.TotalMilliseconds:F1} ms, "
            + $"warm {warmTime.TotalMilliseconds:F1} ms; prepared {prepared}; after the first request {after}");
        Assert.Equal(prepared.Code, after.Code);
        Assert.Equal(prepared.TimeOf(LoadStage.Compiling), after.TimeOf(LoadStage.Compiling));
        Assert.Equal(prepared.TimeOf(LoadStage.DeviceCompiling), after.TimeOf(LoadStage.DeviceCompiling));
    }

    private static (ITaskClient Client, Func<Task> Request) Wrap<TClient>(TClient client, Func<TClient, Task> request)
        where TClient : ITaskClient
        => (client, () => request(client));

    // The image tiled (repeated) onto a larger canvas.
    private static RgbImage Grow(RgbImage image, int width, int height)
    {
        var rgb = new byte[3 * width * height];
        var source = image.Rgb.Span;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                source.Slice(3 * (((y % image.Height) * image.Width) + (x % image.Width)), 3).CopyTo(rgb.AsSpan(3 * ((y * width) + x), 3));
            }
        }

        return new RgbImage(width, height, rgb);
    }
}
