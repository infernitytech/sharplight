using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;

// WebAssembly check (docs/native-aot.md "WebAssembly"): loads a GGUF chat model on the CPU provider and generates greedily, printing
// the token ids so tools/wasm-check/run.sh can compare the browser-wasm run with the same program on the host
// (Sharplight.WasmCheck.Host). Usage: Sharplight.WasmCheck MODEL [MAX_TOKENS] [THREADS] [PROMPT_REPEAT]: THREADS sets the CPU device's
// worker threads (DeviceOptions.Threads, default the provider's: Environment.ProcessorCount); PROMPT_REPEAT > 0 puts that many copies of a
// filler sentence before the prompt, for prefill measurements (the token ids then differ from the plain prompt's).
var invariant = System.Globalization.CultureInfo.InvariantCulture;
string modelPath = args[0];
int maxTokens = args.Length > 1 ? int.Parse(args[1], invariant) : 16;
int? threads = args.Length > 2 && int.Parse(args[2], invariant) is > 0 and var t ? t : null;
int promptRepeat = args.Length > 3 ? int.Parse(args[3], invariant) : 0;
Console.WriteLine($"wasm-check: {RuntimeInformation.RuntimeIdentifier}, {RuntimeInformation.ProcessArchitecture}, " +
    $"Vector128 {Vector128.IsHardwareAccelerated}, Vector256 {Vector256.IsHardwareAccelerated}, {Environment.ProcessorCount} processor(s), " +
    $"main on managed thread {Environment.CurrentManagedThreadId} ({Thread.CurrentThread.Name ?? "unnamed"})");
if (OperatingSystem.IsBrowser())
{
    // The multithreaded browser runtime (WasmEnableThreads, #2125) runs every thread on a web worker it started in advance
    // (pthreadPoolInitialSize, browser.mjs); a thread beyond that pool waits for a worker that never comes up. Bound the thread pool so the
    // pool covers it: runtime threads + thread pool + the engine's session thread + the CPU provider's ProcessorCount - 1 workers.
    ThreadPool.GetMaxThreads(out _, out int io);
    ThreadPool.SetMaxThreads(Environment.ProcessorCount, io);
}

var services = new ServiceCollection()
    .AddSharplightTasks()
    .AddGgufImporter()
    .AddSharplightArchitectures()
    .AddCpuProvider()
    .AddTextGenerator(o =>
    {
        o.ModelPath = modelPath;
        o.ContextLength = 1024;
    });
services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<ITextGenerator>())
    .Configure<ExecutionProviderCatalog>((o, providers) =>
    {
        var provider = providers.Discover().First(d => d.Availability.IsAvailable).Provider;
        var device = provider.GetDevices()[0];
        Console.WriteLine($"wasm-check: device {device.Name}: " + string.Join(", ", device.Capabilities.Select(c => $"{c.Key}={c.Value}")));
        o.Devices = [new DeviceSlot { Device = provider.OpenDevice(device, new DeviceOptions { Threads = threads }) }];
    });
await using var container = services.BuildServiceProvider();
var watch = Stopwatch.StartNew();
var generator = container.GetRequiredService<ITextGenerator>();
Console.WriteLine($"wasm-check: loaded {Path.GetFileName(modelPath)} in {watch.ElapsedMilliseconds} ms");
var options = new TextGenerationOptions { MaxTokens = maxTokens, StopAtEog = false, Sampling = new SamplingOptions { Temperature = 0f } };
string prompt = string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog near the river bank. ", promptRepeat)) +
    "The capital of France is";
var result = await generator.GenerateAsync(prompt, options);
int[] ids = [.. result.Tokens.Where(t => t.Id >= 0).Select(t => t.Id)];
Console.WriteLine($"wasm-check: text: {result.Text.ReplaceLineEndings(" ")}");
Console.WriteLine($"wasm-check: ids: {string.Join(' ', ids)}");
if (result.Stats is { } stats)
{
    Console.WriteLine($"wasm-check: prefill {stats.PromptTokens} tokens in {stats.PrefillTime.TotalMilliseconds:F0} ms " +
        $"({stats.PrefillTokensPerSecond:F1} tok/s), decode {stats.GeneratedTokens} tokens at {stats.DecodeTokensPerSecond:F2} tok/s");
}

return ids.Length == maxTokens ? 0 : 1;
