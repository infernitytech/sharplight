#:project ../../../src/Sharplight/Sharplight.csproj
#:project ../../../src/Sharplight.Cuda/Sharplight.Cuda.csproj
#:property PublishAot=false
using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight;
using Sharplight.Tasks;

// #654: load (definition + first session compile) of a package with stored vs rebuilt graphs on CUDA.
var services = SharplightDefaults.CreateServiceProvider();
var loader = services.GetRequiredService<ModelLoader>();
IExecutionProvider cuda = new Sharplight.Cuda.CudaProvider();
using var device = cuda.OpenDevice(cuda.GetDevices()[0]);
foreach (string mode in args[1..])
{
    var log = new List<string>();
    var sw = Stopwatch.StartNew();
    var options = new LlmLoadOptions { ModelPath = args[0], Devices = [new DeviceSlot { Device = device }], ContextLength = 4096, Log = log.Add };
    options.Adapter.PackageGraphs = mode == "rebuild" ? PackageGraphs.Rebuild : PackageGraphs.Stored;
    using var model = new LlmModel(TaskModel.Load(loader, options));
    double load = sw.Elapsed.TotalMilliseconds;
    using (var session = model.CreateSession())
    {
        session.Process([1, 2, 3, 4]);
    }

    Console.WriteLine($"{mode}: load {load:F0} ms, load + session + first pass {sw.Elapsed.TotalMilliseconds:F0} ms; {string.Join(" | ", log.Where(l => l.StartsWith("Package graphs", StringComparison.Ordinal)))}");
}
