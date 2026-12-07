using System.Diagnostics;
using System.Globalization;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.WebGpuBrowser;

/// <summary>
/// The generation both sides of the WebGPU browser check run (#2130, tools/webgpu-browser/run.sh): a package on one device, greedy
/// tokens from <see cref="Prompt"/> through the public <see cref="ITextGenerator"/>, printed as <c>webgpu-browser: ids: ...</c> lines that
/// run.sh compares. Shared by the browser app (WebGPU device) and the host tool (CPU reference).
/// </summary>
public static class WebGpuBrowserCheck
{
    /// <summary>The prompt of <c>WebGpuLlmTests</c> (tests/Sharplight.WebGpu.Tests).</summary>
    public const string Prompt = "The capital of France is a city that, in the year 1900 and beyond, was known for";

    /// <summary>The context length of the check, also the one the host precompiles for.</summary>
    public const int ContextLength = 256;

    /// <summary>Prompt rows per step, as in <c>WebGpuLlmTests</c>; also the precompiled batch size.</summary>
    public const int BatchTokens = 64;

    /// <summary>Loads <paramref name="modelPath"/> on <paramref name="device"/> and generates <paramref name="tokens"/> tokens greedily.</summary>
    /// <param name="services">Registers the model importers and the provider on top of the task services.</param>
    /// <param name="device">Opens the device to load on (called on a thread-pool thread).</param>
    /// <param name="modelPath">The model (a precompiled package for WebGPU).</param>
    /// <param name="tokens">Tokens to generate.</param>
    /// <returns>The generated token ids.</returns>
    public static async Task<int[]> GenerateAsync(Action<IServiceCollection> services, Func<ExecutionProviderCatalog, IComputeDevice> device,
        string modelPath, int tokens)
    {
        var collection = new ServiceCollection()
            .AddSharplightTasks()
            .AddSharplightArchitectures()
            .AddPackageImporter()
            .AddTextGenerator(o =>
            {
                o.ModelPath = modelPath;
                o.ContextLength = ContextLength;
                o.MaxBatchTokens = BatchTokens;
            });
        services(collection);
        collection.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<ITextGenerator>())
            .Configure<ExecutionProviderCatalog>((o, providers) => o.Devices = [new DeviceSlot { Device = device(providers) }]);
        await using var container = collection.BuildServiceProvider();
        var watch = Stopwatch.StartNew();
        // WebGPU waits must run on the thread pool in the browser (docs/notes/webgpu.md "Browser"): the load creates pipelines.
        var generator = await Task.Run(container.GetRequiredService<ITextGenerator>);
        Console.WriteLine($"webgpu-browser: loaded {Path.GetFileName(modelPath)} in {watch.ElapsedMilliseconds} ms");
        var options = new TextGenerationOptions { MaxTokens = tokens, StopAtEog = false, Sampling = SamplingOptions.Greedy };
        var result = await generator.GenerateAsync(Prompt, options);
        int[] ids = [.. result.Tokens.Where(t => t.Id >= 0).Select(t => t.Id)];
        Console.WriteLine($"webgpu-browser: text: {result.Text.ReplaceLineEndings(" ")}");
        Console.WriteLine($"webgpu-browser: ids: {string.Join(' ', ids)}");
        if (result.Stats is { } stats)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"webgpu-browser: prefill {stats.PromptTokens} tokens in {stats.PrefillTime.TotalMilliseconds:F0} ms, decode {stats.GeneratedTokens} tokens at {stats.DecodeTokensPerSecond:F2} tok/s"));
        }

        return ids;
    }
}
