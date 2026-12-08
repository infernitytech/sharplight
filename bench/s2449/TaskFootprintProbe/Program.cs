// #2449: what a video-generation, upscaling or segmentation task model holds on a CUDA device at each stage of a hosted load and its first
// requests (#2446's FootprintProbe for the other graph-sized kinds).
// Usage: TaskFootprintProbe <kind> <model file or folder> [steps]
//   kind: video-generation (one default-size video, [steps] denoising steps, default 2), image-upscaling (a 1024² and a 300² image),
//         image-segmentation (encode + one point), image-segmentation-semantic (semantic; panoptic and instance too when the client is universal).
// Prints the estimate the host admits the model with (IPreparedModel.Requirements), then per stage this process's device memory (nvidia-smi),
// the device's allocation tally (UsedByUs) and its peak during the stage (sampled every ms), the model's compilations (TaskModel.DeviceMemoryBytes)
// and their peak, and the instance's ResidentBytes.
using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting;
using Sharplight.Hosting.Loaders;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

string kind = args[0];
string path = args[1];
int steps = args.Length > 2 ? int.Parse(args[2]) : 2;
using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
var provider = new Sharplight.Cuda.CudaProvider();
var device = provider.OpenDevice(provider.GetDevices()[0]);
var options = TaskLoadOptions.ForKind(kind);
options.ModelPath = path;
options.Devices = [new DeviceSlot { Device = device }];

if (Environment.GetEnvironmentVariable("PROBE_GRAPHS") == "1")
{
    // Each component graph's estimate at its built size on the device, and the client factory's sum.
    using var sized = TaskModel.Load(services.GetRequiredService<ModelLoader>(), options);
    foreach (var component in sized.Description.Components)
    {
        foreach (string graph in component.Graphs)
        {
            try
            {
                var part = sized.EstimateComponent(component.Role, graph);
                Console.WriteLine($"graph {component.Role}/{graph}: weights {part.WeightBytes >> 20} MiB, state {part.StateBytes >> 20} MiB, activations {part.ActivationBytes >> 20} MiB");
            }
            catch (Exception e)
            {
                Console.WriteLine($"graph {component.Role}/{graph}: {e.GetType().Name}");
            }
        }
    }

    var clientType = TaskKindClients.ClientTypes[kind];
    Console.WriteLine($"factory estimate on the device: {services.GetRequiredService<TaskClientProvider>().EstimateFootprint(clientType, sized)}");
}

var loader = new TaskModelLoader(kind, options, [new ComputeDeviceMemoryDomain(device)], services);
long baseOurs = device.GetMemoryInfo().UsedByUs;
long baseProcess = ProcessMiB();
Console.WriteLine($"model {path} ({kind})");
Console.WriteLine($"baseline: process {baseProcess} MiB");
var prepared = loader.Prepare();
long estimate = prepared.Requirements.Sum(r => r.Bytes);
Console.WriteLine($"estimate {estimate >> 20} MiB (TaskModelLoader.Prepare)");
var sw = Stopwatch.StartNew();
long peakOurs = 0;
long peakTracked = 0;
TaskModelInstance? current = null;
using var stop = new CancellationTokenSource();
var sampler = new Thread(() =>
{
    while (!stop.IsCancellationRequested)
    {
        peakOurs = Math.Max(peakOurs, device.GetMemoryInfo().UsedByUs - baseOurs);
        if (current is { } loaded)
        {
            peakTracked = Math.Max(peakTracked, loaded.Model.DeviceMemoryBytes);
        }

        Thread.Sleep(1);
    }
}) { IsBackground = true };
sampler.Start();
using var instance = (TaskModelInstance)prepared.Load(null);
current = instance;
Report($"loaded + prepared ({sw.ElapsedMilliseconds} ms)");
switch (kind)
{
    case "video-generation":
    {
        var generator = instance.GetClient<IVideoGenerator>();
        var defaults = generator.Defaults;
        var request = new VideoGenerationRequest { Prompt = "a red fox running through the snow" };
        if (generator.Capabilities.RequiresImage)
        {
            request = request with { Image = Image(defaults.Width, defaults.Height) };
        }

        if (generator.Capabilities.SupportsLastImage && generator.Capabilities.RequiresImage)
        {
            request = request with { LastImage = Image(defaults.Width, defaults.Height) };
        }

        sw.Restart();
        var result = await generator.GenerateAsync(request, new VideoGenerationOptions { Steps = steps, Seed = 1 });
        Report($"video {result.Video.Frames.Count} frames {result.Video.Frames[0].Width}x{result.Video.Frames[0].Height}, {steps} steps ({sw.ElapsedMilliseconds} ms)");
        break;
    }

    case "image-upscaling":
    {
        var upscaler = instance.GetClient<IImageUpscaler>();
        foreach (int side in new[] { 1024, 300 })
        {
            sw.Restart();
            using var image = Image(side, side);
            using var result = await upscaler.UpscaleAsync(image);
            Report($"upscale {side}x{side} -> {result.Width}x{result.Height} ({sw.ElapsedMilliseconds} ms)");
        }

        break;
    }

    case "image-segmentation":
    {
        var segmenter = instance.GetClient<IPromptableSegmenter>();
        sw.Restart();
        using var image = Image(1024, 768);
        using var result = await segmenter.SegmentAsync(image, SegmentationPrompt.FromPoint(500, 400));
        Report($"segment 1024x768, one point ({sw.ElapsedMilliseconds} ms)");
        break;
    }

    case "image-segmentation-semantic":
    {
        var segmenter = instance.GetClient<ISemanticSegmenter>();
        using var square = Image(512, 512);
        sw.Restart();
        using (var result = await segmenter.SegmentAsync(square))
        {
            Report($"semantic 512x512 ({sw.ElapsedMilliseconds} ms)");
        }

        if (segmenter is IUniversalSegmenter universal)
        {
            sw.Restart();
            using (var panoptic = await universal.SegmentPanopticAsync(square))
            {
                Report($"panoptic 512x512 ({sw.ElapsedMilliseconds} ms)");
            }

            sw.Restart();
            using (var detected = await universal.DetectAsync(square))
            {
                Report($"instance 512x512 ({sw.ElapsedMilliseconds} ms)");
            }
        }

        break;
    }

    default:
        throw new ArgumentException($"unknown kind {kind}");
}

stop.Cancel();
sampler.Join();
Console.WriteLine($"peak: UsedByUs +{peakOurs >> 20} MiB, compilations {peakTracked >> 20} MiB; estimate {estimate >> 20} MiB "
    + $"({(estimate >= peakOurs ? "at or above" : "BELOW")} the peak)");

void Report(string stage)
    => Console.WriteLine($"{stage}: process {ProcessMiB()} MiB (+{ProcessMiB() - baseProcess}), UsedByUs +{(device.GetMemoryInfo().UsedByUs - baseOurs) >> 20} MiB "
        + $"(peak +{peakOurs >> 20}), tracked {current!.Model.DeviceMemoryBytes >> 20} MiB (peak {peakTracked >> 20}), resident {current.ResidentBytes >> 20} MiB");

static RgbImage Image(int width, int height)
{
    var rgb = new byte[width * height * 3];
    for (int i = 0; i < rgb.Length; i++)
    {
        rgb[i] = (byte)((i * 37 / 3) ^ (i / (width * 3)));
    }

    return new RgbImage(width, height, rgb);
}

static long ProcessMiB()
{
    var psi = new ProcessStartInfo("nvidia-smi", "--query-compute-apps=pid,used_memory --format=csv,noheader,nounits") { RedirectStandardOutput = true };
    using var p = Process.Start(psi)!;
    string output = p.StandardOutput.ReadToEnd();
    p.WaitForExit();
    foreach (var line in output.Split('\n', StringSplitOptions.RemoveEmptyEntries))
    {
        var parts = line.Split(',');
        if (int.TryParse(parts[0].Trim(), out int pid) && pid == Environment.ProcessId)
        {
            return long.Parse(parts[1].Trim());
        }
    }

    return 0;
}
