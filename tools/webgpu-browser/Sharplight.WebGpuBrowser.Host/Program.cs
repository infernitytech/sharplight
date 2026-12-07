using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.WebGpu;
using Sharplight.WebGpuBrowser;

// Host side of the WebGPU browser check (#2130, tools/webgpu-browser/run.sh).
//   prepare MODEL.gguf PROFILE.json OUT.slm   converts the model to a package and precompiles it for the browser's WebGPU device profile
//                                             (WGSL for its code target; the browser has no shader compiler)
//   reference MODEL TOKENS                    the greedy tokens of the browser check on the CPU provider
if (args.Length >= 4 && args[0] == "prepare")
{
    await using var services = new ServiceCollection().AddSharplightTasks().AddGgufImporter().AddSharplightArchitectures().BuildServiceProvider();
    var tools = services.GetRequiredService<PackageTools>();
    tools.Convert(args[1], args[3]);
    var profile = DeviceProfile.Load(args[2]);
    using var provider = new WebGpuProvider();
    var result = await tools.PrecompileAsync(args[3], [PrecompileTarget.Profile(provider, profile)], new PrecompileOptions
    {
        ContextLength = WebGpuBrowserCheck.ContextLength,
        BatchTokens = WebGpuBrowserCheck.BatchTokens,
    });
    foreach (var skipped in result.Skipped)
    {
        Console.Error.WriteLine($"webgpu-browser: skipped {skipped}");
    }

    Console.WriteLine($"webgpu-browser: precompiled {Path.GetFileName(args[3])} for {profile.CodeTarget} in {result.Elapsed.TotalSeconds:F1} s: " +
        $"{result.StoredSets.Count} set(s), {result.StoredBytes / 1024} KiB, package {result.PackageBytes / (1024 * 1024)} MiB");
    return result.Skipped.Count == 0 && result.StoredSets.Count + result.UnchangedSets.Count > 0 ? 0 : 1;
}

if (args.Length >= 3 && args[0] == "reference")
{
    int tokens = int.Parse(args[2], System.Globalization.CultureInfo.InvariantCulture);
    int[] ids = await WebGpuBrowserCheck.GenerateAsync(services => services.AddGgufImporter().AddCpuProvider(), OpenCpu, args[1], tokens);
    return ids.Length == tokens ? 0 : 1;
}

Console.Error.WriteLine("usage: prepare MODEL.gguf PROFILE.json OUT.slm | reference MODEL TOKENS");
return 2;

static IComputeDevice OpenCpu(ExecutionProviderCatalog providers)
{
    if (!providers.TryFind(CpuProvider.ProviderName, out var provider))
    {
        throw new InvalidOperationException("The CPU provider is not registered.");
    }

    return provider.OpenDevice(provider.GetDevices()[0]);
}
