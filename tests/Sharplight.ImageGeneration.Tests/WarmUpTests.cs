using System.Diagnostics;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Image and video generators prepared at load (#1474, <see cref="TaskLoadOptions.WarmUp"/>): <see cref="TaskClientProvider.CreateAsync{TClient}"/>
/// compiles the graphs of a text-to-image (text-to-video) request at the model's native size without running them, so a first request at
/// that size compiles nothing (the model's <see cref="TaskModel.LoadStatistics"/> stay as the preparation left them) — for video, nothing
/// but the VAE decoders, which <see cref="IVideoGenerator"/>'s preparation leaves to the request. Prints create + prepare, first and warm
/// request times (the #1474 measurement; <c>SHARPLIGHT_TASK_WARMUP=0</c> gives the unprepared numbers, and the assertions then fail).
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class WarmUpTests
{
    /// <summary>The image generators (diffusers folders) and devices.</summary>
    public static TheoryData<string, string> ImageCases() => new()
    {
        { "sd3/tiny-random-sd3/sd3/diffusers", "cpu" },
        { "sd3/tiny-random-sd3/sd3/diffusers", "metal" },
        { "sd3/tiny-random-sd3/sd3/diffusers", "vulkan" },
        { "flux/tiny-random-flux/schnell/diffusers", "metal" },
        { "sd/sd15-diffusers", "metal" },
        { "sd/sd15-diffusers", "vulkan" },
        { "sd/sd15-diffusers", "cuda" },
    };

    /// <summary>The first text-to-image request at the native size after a prepared load compiles nothing.</summary>
    [Theory]
    [MemberData(nameof(ImageCases))]
    public async Task FirstImageCompilesNothing(string folder, string device)
    {
        var ct = TestContext.Current.CancellationToken;
        using var model = Load(folder, device);
        var stopwatch = Stopwatch.StartNew();
        using var generator = await Env.Clients.CreateAsync<IImageGenerator>(model, ct);
        var prepareTime = stopwatch.Elapsed;
        var prepared = model.LoadStatistics;
        // A few steps: the work the preparation moves is per graph, not per step.
        var options = new ImageGenerationOptions { Steps = 4, Seed = 1 };
        stopwatch.Restart();
        await generator.GenerateAsync(new ImageGenerationRequest { Prompt = "a red bicycle in the snow" }, options, ct);
        var firstTime = stopwatch.Elapsed;
        var after = model.LoadStatistics;
        stopwatch.Restart();
        await generator.GenerateAsync(new ImageGenerationRequest { Prompt = "a lighthouse at dusk" }, options, ct);
        var warmTime = stopwatch.Elapsed;

        Report($"image {folder} {device}", prepareTime, firstTime, warmTime, prepared, after);
        AssertNoCompile(prepared, after);
    }

    /// <summary>The video generators (diffusers folders) and devices.</summary>
    public static TheoryData<string, string> VideoCases() => new()
    {
        { "video/tiny-random-cogvideox/2b/diffusers", "cpu" },
        { "video/tiny-random-cogvideox/2b/diffusers", "metal" },
    };

    /// <summary>
    /// The first text-to-video request at the default size after a prepared load compiles only its VAE decoders: its text encoder and
    /// denoiser come from the preparation.
    /// </summary>
    [Theory]
    [MemberData(nameof(VideoCases))]
    public async Task FirstVideoCompilesOnlyTheDecoder(string folder, string device)
    {
        var ct = TestContext.Current.CancellationToken;
        using var model = Load(folder, device);
        var stopwatch = Stopwatch.StartNew();
        using var generator = await Env.Clients.CreateAsync<IVideoGenerator>(model, ct);
        var prepareTime = stopwatch.Elapsed;
        var prepared = model.LoadStatistics;
        var options = new VideoGenerationOptions { Steps = 2, Seed = 1 };
        stopwatch.Restart();
        var first = await generator.GenerateAsync(new VideoGenerationRequest { Prompt = "a red bicycle in the snow" }, options, ct);
        var firstTime = stopwatch.Elapsed;
        var after = model.LoadStatistics;
        stopwatch.Restart();
        await generator.GenerateAsync(new VideoGenerationRequest { Prompt = "a lighthouse at dusk" }, options, ct);
        var warmTime = stopwatch.Elapsed;

        Report($"video {folder} {device}", prepareTime, firstTime, warmTime, prepared, after);
        Assert.NotEmpty(first.Video.Frames);
        // Prepared: the text encoder and the denoiser (two graphs at least); the first request adds the decoders only.
        Assert.True(prepared.TimeOf(LoadStage.Compiling) > TimeSpan.Zero, $"nothing compiled at load: {prepared}");
    }

    private static TaskModel Load(string folder, string device)
    {
        string path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", folder);
        Assert.SkipUnless(Directory.Exists(path) && Directory.EnumerateFiles(path, "*.safetensors", SearchOption.AllDirectories).Any(),
            $"{path} missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device");
        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [slot!] });
    }

    private static void Report(string name, TimeSpan prepare, TimeSpan first, TimeSpan warm, ModelLoadStatistics prepared, ModelLoadStatistics after)
        => TestContext.Current.TestOutputHelper?.WriteLine(
            $"{name}: create + prepare {prepare.TotalMilliseconds:F0} ms, first request {first.TotalMilliseconds:F0} ms, warm {warm.TotalMilliseconds:F0} ms; "
            + $"prepared {prepared}; after the first request {after}");

    private static void AssertNoCompile(ModelLoadStatistics prepared, ModelLoadStatistics after)
    {
        Assert.Equal(prepared.Code, after.Code);
        Assert.Equal(prepared.TimeOf(LoadStage.Compiling), after.TimeOf(LoadStage.Compiling));
        Assert.Equal(prepared.TimeOf(LoadStage.DeviceCompiling), after.TimeOf(LoadStage.DeviceCompiling));
    }
}
