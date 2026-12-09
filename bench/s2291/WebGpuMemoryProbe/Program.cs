using System.Globalization;
using Microsoft.Extensions.DependencyInjection;
using Sharplight;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.WebGpu;

// #2291: loads a GGUF LLM on the WebGPU device, generates 16 greedy tokens and prints them; the load's timing log has a line per WebGPU
// segment with its DeviceMemoryBytes and the program's buffers by kind ("[load] webgpu segment ..."). (TaskModel.DeviceMemoryBytes does
// not see an LLM's sessions: LlmModel compiles them itself.)
// Usage: WebGpuMemoryProbe <model.gguf> [context] [batch-tokens] (pin the GPU as in docs/notes/webgpu.md "Testing").
string path = args[0];
int context = args.Length > 1 ? int.Parse(args[1], CultureInfo.InvariantCulture) : 2048;
int batch = args.Length > 2 ? int.Parse(args[2], CultureInfo.InvariantCulture) : 512;
var provider = new WebGpuProvider(new WebGpuProviderOptions());
using var services = SharplightDefaults.CreateServiceProvider();
DeviceInfo adapter = provider.GetDevices()[0];
Console.WriteLine($"adapter: {adapter.Name} | kind {adapter.Kind} | vendor '{adapter.Vendor}' | {adapter.Driver} | concurrent workgroups {adapter.ConcurrentWorkgroups}");
using var device = provider.OpenDevice(adapter);
var loader = services.GetRequiredService<ModelLoader>();
var task = TaskModel.Load(loader, new LlmLoadOptions
{
    ModelPath = path,
    Devices = [new DeviceSlot { Device = device }],
    ContextLength = context,
    MaxBatchTokens = batch,
    LoadTiming = true,
    Log = s => Console.WriteLine(s),
});
using var model = new LlmModel(task);
var generator = model.CreateTextGenerator();
var text = new System.Text.StringBuilder();
await foreach (var token in generator.GenerateStreamingAsync("The capital of France is a city that, in the year 1900 and beyond, was known for",
    new TextGenerationOptions { MaxTokens = 16, Sampling = SamplingOptions.Greedy }))
{
    text.Append(token.Text);
}

Console.WriteLine("text: " + text.ToString().Replace('\n', ' '));
