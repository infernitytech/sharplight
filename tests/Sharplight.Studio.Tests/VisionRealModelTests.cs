using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The segmentation, text recognition and upscaling modes of the Vision page on the real engine runtime and the small real models
/// (skipped when they are not on disk): each is recognized by the library, loads through the runtime and runs through the page.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class VisionRealModelTests
{
    private static readonly string s_home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    // Models of the first vision rounds live in models/vision, those of the popularity sweep in models/vision-sweep.
    private static string FolderOf(string name) => Path.Combine(s_home, Directory.Exists(Path.Combine(s_home, "models/vision", name)) ? "models/vision" : "models/vision-sweep", name);

    [Fact]
    public Task Segmentation_RunsWithARealSam2Model() => RunAsync("sam2.1-hiera-tiny", "model.safetensors", ModelKinds.ImageSegmentation, VisionMode.Segment, page =>
    {
        Assert.NotEmpty(page.Rows);
        Assert.True(page.Rows.Max(row => row.Score) > 0.3);
        Assert.NotNull(page.MainPng);
    });

    [Fact]
    public Task Ocr_RunsWithARealTrOcrModel() => RunAsync("trocr-base-printed", "model.safetensors", ModelKinds.Ocr, VisionMode.Ocr, page => Assert.NotEmpty(page.ResultText.Trim()));

    /// <summary>
    /// GOT-OCR 2.0 is a chat model (#803): the picker offers it in OCR mode once it loaded, its tasks fill the task choice, and both read the sample as
    /// transformers does (the #726 references, <c>sharplight-reference.json</c> next to the checkpoint) through the model's batching engine.
    /// </summary>
    [Fact]
    public Task Ocr_RunsWithARealGotOcr2ChatModel() => RunAsync("GOT-OCR-2.0-hf", "model.safetensors", ModelKinds.TextGeneration, VisionMode.Ocr, async page =>
    {
        using var reference = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(FolderOf("GOT-OCR-2.0-hf"), "sharplight-reference.json")));
        var tasks = reference.RootElement.GetProperty("tasks");
        Assert.Equal(tasks.GetProperty("text").GetProperty("text").GetString()!.Trim(), page.ResultText);
        var choice = page.Panel.Parameters.OfType<ViewModels.Inference.Parameters.ChoiceParameterViewModel>().Single(parameter => parameter.Key == "ocrtask");
        Assert.True(choice.IsVisibleNow);
        Assert.Equal(["", "text", "format"], choice.Choices.Select(c => c.Value));
        choice.Deserialize("format");
        page.RunCommand.Execute(null);
        var item = page.Queue.Items[^1];
        await item.Completion.WaitAsync(TimeSpan.FromMinutes(5), TestContext.Current.CancellationToken);
        Assert.True(item.Status == RunStatus.Completed, item.Detail);
        Assert.Equal(tasks.GetProperty("format").GetProperty("text").GetString()!.Trim(), page.ResultText);
    }, maxTokens: 160);

    [Fact]
    public Task Upscaling_RunsWithARealRealEsrganModel() => RunAsync("realesrgan-x4plus", "RealESRGAN_x4plus.pth", ModelKinds.ImageUpscaling, VisionMode.Upscale, page =>
    {
        Assert.NotNull(page.AfterPng);
        var input = PngCodec.Decode(page.MainPng!);
        var output = PngCodec.Decode(page.AfterPng!);
        Assert.Equal((input.Width * 4, input.Height * 4), (output.Width, output.Height));
    });

    [Fact]
    public Task Upscaling_RunsWithARealSwinIrModel() => RunAsync("swinir-classical-x4", "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth", ModelKinds.ImageUpscaling, VisionMode.Upscale, page =>
    {
        Assert.NotNull(page.AfterPng);
        var input = PngCodec.Decode(page.MainPng!);
        var output = PngCodec.Decode(page.AfterPng!);
        Assert.Equal((input.Width * 4, input.Height * 4), (output.Width, output.Height));
    });

    [Fact]
    public Task Classification_RunsWithARealTimmResNetModel() => RunAsync("resnet50.a1_in1k", "model.safetensors", ModelKinds.ImageClassification, VisionMode.Classify, page => Assert.NotEmpty(page.Rows));

    [Fact]
    public Task Detection_RunsWithARealRtDetrR50Model() => RunAsync("rtdetr_r50vd", "model.safetensors", ModelKinds.ObjectDetection, VisionMode.Detect, page => Assert.NotEmpty(page.Rows));

    private static Task RunAsync(string name, string weights, string kind, VisionMode mode, Action<VisionPageViewModel> check)
        => RunAsync(name, weights, kind, mode, page =>
        {
            check(page);
            return Task.CompletedTask;
        });

    private static async Task RunAsync(string name, string weights, string kind, VisionMode mode, Func<VisionPageViewModel, Task> check, int? maxTokens = null)
    {
        string folder = FolderOf(name);
        string sample = Path.Combine(folder, "sharplight-sample.png");
        Assert.SkipUnless(File.Exists(Path.Combine(folder, weights)) && File.Exists(sample), $"{name} not found");
        using var fakes = new TestServices();
        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        Assert.SkipWhen(runtime.Devices.Count == 0, "no compute device");
        var services = fakes.Services with { Runtime = runtime };
        var ct = TestContext.Current.CancellationToken;

        var inspected = ModelInspector.Inspect(folder);
        Assert.Equal(kind, inspected.Kind);
        var settings = new LoadSettings { DeviceId = runtime.Devices[0].Id, ContextLength = 2048, BatchTokens = 256 };
        await runtime.LoadAsync(new ModelLoadRequest(name, folder, settings, [], Kind: inspected.Kind), new SynchronousProgress<LoadStatus>(_ => { }), ct);

        var page = new VisionPageViewModel(services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.Equal(mode, page.Mode);
        Assert.True(await page.Source.SetFileAsync(sample));
        if (maxTokens is { } tokens)
        {
            page.Panel.Parameters.OfType<ViewModels.Inference.Parameters.NumberParameterViewModel>().Single(parameter => parameter.Key == "maxtokens").Value = tokens;
        }

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await item.Completion.WaitAsync(TimeSpan.FromMinutes(5), ct);
        await page.Refresh.WaitAsync(ct);

        Assert.True(item.Status == RunStatus.Completed, item.Detail);
        Assert.Single(page.Gallery.Items);
        await check(page);
    }
}
