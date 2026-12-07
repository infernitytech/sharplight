using System.Globalization;
using System.Runtime.InteropServices.JavaScript;
using System.Runtime.Versioning;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Runtime;
using Sharplight.WebGpu;

namespace Sharplight.WebGpuBrowser;

/// <summary>The browser entry points of the WebGPU check (#2130): device profile export and greedy generation on the WebGPU device.</summary>
[SupportedOSPlatform("browser")]
public static partial class BrowserDemo
{
    /// <summary>
    /// Prints the profile of the browser's WebGPU device (<c>webgpu-browser: profile {json}</c>), which the host precompiles the model for:
    /// Slang does not run in WebAssembly, so the browser loads WGSL compiled on the host for its code target (<c>wgsl_sg&lt;N&gt;_s&lt;slots&gt;</c>).
    /// </summary>
    /// <returns>A task that completes when the profile was printed.</returns>
    [JSExport]
    public static Task ProfileAsync() => Task.Run(() =>
    {
        using var provider = new WebGpuProvider();
        var info = provider.GetDevices().FirstOrDefault() ?? throw new InvalidOperationException("WebGPU: " + provider.CheckAvailability().Reason);
        using var device = provider.OpenDevice(info);
        var profile = device.CreateProfile() ?? throw new InvalidOperationException("The WebGPU device has no profile.");
        Console.WriteLine($"webgpu-browser: device {info.Name}, code target {profile.CodeTarget}");
        Console.WriteLine("webgpu-browser: profile " + profile.ToJson().ReplaceLineEndings(" "));
    });

    /// <summary>
    /// Loads a package precompiled for this device's profile on the WebGPU device and generates greedily. With <paramref name="forced"/>
    /// (the host CPU's tokens), also writes the logits of every teacher-forced step to <paramref name="logitsPath"/>
    /// (<see cref="WebGpuBrowserCheck.WriteLogits"/>), which the host compares with its own (near ties, logit difference).
    /// </summary>
    /// <param name="modelPath">The package in the runtime's file system (main.js copies it there).</param>
    /// <param name="tokens">Tokens to generate.</param>
    /// <param name="disableUniformityAnalysis">
    /// <see cref="WebGpuProviderOptions.DisableUniformityAnalysis"/>: a diagnostic (the kernels prove their uniformity to Tint, #2146); Chrome
    /// accepts it only with unsafe WebGPU APIs.
    /// </param>
    /// <param name="forced">Space-separated token ids to teacher-force, or empty.</param>
    /// <param name="logitsPath">Where the teacher-forced logits go in the runtime's file system.</param>
    /// <returns>A task that completes when the tokens were printed (and the logits written).</returns>
    [JSExport]
    public static async Task GenerateAsync(string modelPath, int tokens, bool disableUniformityAnalysis, string forced, string logitsPath)
    {
        void Services(IServiceCollection services) => services.AddWebGpuProvider(o => o.DisableUniformityAnalysis = disableUniformityAnalysis);
        await WebGpuBrowserCheck.GenerateAsync(Services, OpenWebGpu, modelPath, tokens);
        int[] ids = [.. forced.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(t => int.Parse(t, CultureInfo.InvariantCulture))];
        if (ids.Length > 0)
        {
            WebGpuBrowserCheck.WriteLogits(logitsPath, await WebGpuBrowserCheck.TeacherForcedLogitsAsync(Services, OpenWebGpu, modelPath, ids));
            Console.WriteLine($"webgpu-browser: teacher-forced logits of {ids.Length} step(s) in {logitsPath}");
        }
    }

    private static IComputeDevice OpenWebGpu(ExecutionProviderCatalog providers)
    {
        if (!providers.TryFind(WebGpuProvider.ProviderName, out var provider))
        {
            throw new InvalidOperationException("The WebGPU provider is not registered.");
        }

        var info = provider.GetDevices().FirstOrDefault() ?? throw new InvalidOperationException("WebGPU: " + provider.CheckAvailability().Reason);
        Console.WriteLine($"webgpu-browser: device {info.Name}");
        return provider.OpenDevice(info);
    }
}
