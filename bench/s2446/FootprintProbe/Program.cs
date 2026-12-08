// #2446: what an image-generation task model holds on a CUDA device at each stage of a hosted load and its first requests.
// Usage: FootprintProbe <model file or folder> [width height]
// Prints per stage: this process's device memory (nvidia-smi), the device's used memory (cuMemGetInfo), the model's tracked
// compilation bytes (TaskModel.DeviceMemoryBytes) and the instance's ResidentBytes, next to the file estimate.
using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting;
using Sharplight.Hosting.Loaders;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

string path = args[0];
int? width = args.Length > 2 ? int.Parse(args[1]) : null;
int? height = args.Length > 2 ? int.Parse(args[2]) : null;
using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
var provider = new Sharplight.Cuda.CudaProvider();
var device = provider.OpenDevice(provider.GetDevices()[0]);
var slot = new DeviceSlot { Device = device };
var options = TaskLoadOptions.ForKind(ModelKinds.ImageGeneration);
options.ModelPath = path;
options.Devices = [slot];
if (Environment.GetEnvironmentVariable("PROBE_HEADER") == "1")
{
    var header = TaskLoadOptions.ForKind(ModelKinds.ImageGeneration);
    header.ModelPath = path;
    for (int i = 0; i < 2; i++)
    {
        var watch = Stopwatch.StartNew();
        using var sized = TaskModel.Load(services.GetRequiredService<ModelLoader>(), header);
        Console.WriteLine($"definition load without devices: {watch.ElapsedMilliseconds} ms, GC heap {GC.GetTotalMemory(false) >> 20} MiB");
    }
}

var loader = new TaskModelLoader(ModelKinds.ImageGeneration, options, [new ComputeDeviceMemoryDomain(device)], services);
long baseUsed = Used();
long baseOurs = device.GetMemoryInfo().UsedByUs;
long baseProcess = ProcessMiB();
Console.WriteLine($"model {path}");
Console.WriteLine($"baseline: process {baseProcess} MiB, device used {baseUsed >> 20} MiB");
var prepared = loader.Prepare();
Console.WriteLine($"estimate {prepared.Requirements.Sum(r => r.Bytes) >> 20} MiB (TaskModelLoader.Prepare)");
var sw = Stopwatch.StartNew();
using var instance = (TaskModelInstance)prepared.Load(null);
Report($"loaded + prepared ({sw.ElapsedMilliseconds} ms)", instance);
var generator = instance.GetClient<IImageGenerator>();
var request = new ImageGenerationRequest { Prompt = "a red fox in the snow, photograph" };
foreach (int count in new[] { 1, 4 })
{
    sw.Restart();
    var result = await generator.GenerateAsync(request, new ImageGenerationOptions { Count = count, Seed = 1, Width = width, Height = height });
    Report($"{count} image(s) {result.Images[0].Width}x{result.Images[0].Height} ({sw.ElapsedMilliseconds} ms)", instance);
}

long Used()
{
    var info = device.GetMemoryInfo();
    return info.Total - info.Available;
}

void Report(string stage, TaskModelInstance instance)
    => Console.WriteLine($"{stage}: process {ProcessMiB()} MiB (+{ProcessMiB() - baseProcess}), device used +{(Used() - baseUsed) >> 20} MiB, UsedByUs +{(device.GetMemoryInfo().UsedByUs - baseOurs) >> 20} MiB, "
        + $"tracked {instance.Model.DeviceMemoryBytes >> 20} MiB, resident {instance.ResidentBytes >> 20} MiB");

static long ProcessMiB()
{
    var psi = new ProcessStartInfo("nvidia-smi", "--query-compute-apps=pid,used_memory --format=csv,noheader,nounits") { RedirectStandardOutput = true };
    using var p = Process.Start(psi)!;
    string output = p.StandardOutput.ReadToEnd();
    p.WaitForExit();
    foreach (var line in output.Split('\n', StringSplitOptions.RemoveEmptyEntries))
    {
        var parts = line.Split(',');
        if (int.Parse(parts[0].Trim()) == Environment.ProcessId)
        {
            return long.Parse(parts[1].Trim());
        }
    }

    return 0;
}
