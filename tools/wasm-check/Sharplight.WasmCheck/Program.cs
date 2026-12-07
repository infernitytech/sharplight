using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;

// WebAssembly check (docs/native-aot.md "WebAssembly"): loads a GGUF chat model on the CPU provider and generates greedily, printing
// the token ids so tools/wasm-check/run.sh can compare the browser-wasm run with the same program on the host
// (Sharplight.WasmCheck.Host). Usage: Sharplight.WasmCheck MODEL [MAX_TOKENS].
string modelPath = args[0];
int maxTokens = args.Length > 1 ? int.Parse(args[1], System.Globalization.CultureInfo.InvariantCulture) : 16;
Console.WriteLine($"wasm-check: {RuntimeInformation.RuntimeIdentifier}, {RuntimeInformation.ProcessArchitecture}, " +
    $"Vector128 {Vector128.IsHardwareAccelerated}, Vector256 {Vector256.IsHardwareAccelerated}, {Environment.ProcessorCount} processor(s)");
var services = new ServiceCollection()
    .AddSharplightTasks()
    .AddGgufImporter()
    .AddSharplightArchitectures()
    .AddCpuProvider()
    .AddTextGenerator(o =>
    {
        o.ModelPath = modelPath;
        o.ContextLength = 256;
    });
services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<ITextGenerator>())
    .Configure<ExecutionProviderCatalog>((o, providers) =>
    {
        var provider = providers.Discover().First(d => d.Availability.IsAvailable).Provider;
        var device = provider.GetDevices()[0];
        Console.WriteLine($"wasm-check: device {device.Name}: " + string.Join(", ", device.Capabilities.Select(c => $"{c.Key}={c.Value}")));
        o.Devices = [new DeviceSlot { Device = provider.OpenDevice(device) }];
    });
await using var container = services.BuildServiceProvider();
var watch = Stopwatch.StartNew();
var generator = container.GetRequiredService<ITextGenerator>();
Console.WriteLine($"wasm-check: loaded {Path.GetFileName(modelPath)} in {watch.ElapsedMilliseconds} ms");
var options = new TextGenerationOptions { MaxTokens = maxTokens, StopAtEog = false, Sampling = new SamplingOptions { Temperature = 0f } };
var result = await generator.GenerateAsync("The capital of France is", options);
int[] ids = [.. result.Tokens.Where(t => t.Id >= 0).Select(t => t.Id)];
Console.WriteLine($"wasm-check: text: {result.Text.ReplaceLineEndings(" ")}");
Console.WriteLine($"wasm-check: ids: {string.Join(' ', ids)}");
if (result.Stats is { } stats)
{
    Console.WriteLine($"wasm-check: prefill {stats.PromptTokens} tokens in {stats.PrefillTime.TotalMilliseconds:F0} ms " +
        $"({stats.PrefillTokensPerSecond:F1} tok/s), decode {stats.GeneratedTokens} tokens at {stats.DecodeTokensPerSecond:F2} tok/s");
}

return ids.Length == maxTokens ? 0 : 1;
