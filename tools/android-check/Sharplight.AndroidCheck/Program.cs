using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Llm;

// The CPU check of the Android build (#708, docs/android.md "Build"): one NativeAOT executable that runs the same way on a desktop and
// on an Android device (adb shell), so the two outputs can be compared (compare.py).
//
//   Sharplight.AndroidCheck OUT.json [--llm MODEL.gguf] [--onnx MODEL.onnx]...
//
// It writes the CPU device's capabilities (isa: neondot means the sdot int-dot tier is on, performance_cores the big.LITTLE choice),
// the greedy continuation of a fixed prompt (ids and text), per ONNX model its first output for a seeded random input, and the bits of
// the platform math library's results (`libm`) for the scalar functions the CPU kernels call (softmax tails, RoPE tables, ...): a
// NativeAOT build calls the C library's libm, so the termux image's older bionic, Android's current one and glibc may round
// differently (#1014: the x64 container's greedy ids parted from the desktop's at the same tier, the emulator's did not).
if (args.Length < 1)
{
    Console.Error.WriteLine("usage: Sharplight.AndroidCheck OUT.json [--llm MODEL.gguf] [--onnx MODEL.onnx]...");
    return 2;
}

string outPath = args[0];
string? llm = null;
var onnx = new List<string>();
for (int i = 1; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--llm" when i + 1 < args.Length: llm = args[++i]; break;
        case "--onnx" when i + 1 < args.Length: onnx.Add(args[++i]); break;
        default: Console.Error.WriteLine($"unknown argument {args[i]}"); return 2;
    }
}

const string Prompt = "The capital of France is";
const int NewTokens = 32;

var cpu = new CpuProvider();
var info = cpu.GetDevices()[0];
Console.WriteLine($"android-check: {info.Name}, {Environment.OSVersion}, {string.Join(", ", info.Capabilities.Select(c => $"{c.Key}={c.Value}"))}");
// The memory the planner sees (MemAvailable within the cgroup's limit): an emulator's 2 GB left too little for SmolLM2 once (#797).
if (cpu.QueryMemory(info) is { } memory)
{
    const double GiB = 1024.0 * 1024 * 1024;
    Console.WriteLine($"android-check: memory total {memory.Total / GiB:F2} GiB, available {(memory.Budget - memory.Usage) / GiB:F2} GiB");
}

using var stream = File.Create(outPath);
using var json = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true });
json.WriteStartObject();
json.WriteString("rid", RuntimeInformation.RuntimeIdentifier);
json.WriteString("os", Environment.OSVersion.ToString());
json.WriteBoolean("android", OperatingSystem.IsAndroid());
json.WriteString("device", info.Name);
json.WriteStartObject("capabilities");
foreach (var (key, value) in info.Capabilities.OrderBy(c => c.Key, StringComparer.Ordinal))
{
    json.WriteString(key, value);
}

json.WriteEndObject();

if (llm is not null)
{
    var services = new ServiceCollection()
        .AddCpuProvider()
        .AddBuiltinArchitectures()
        .AddGgufImporter()
        .AddSharplightTasks()
        .AddTextGenerator((o, sp) =>
        {
            o.ModelPath = llm;
            o.Devices = [new DeviceSlot { Device = cpu.OpenDevice(info) }];
        });
    await using var provider = services.BuildServiceProvider();
    var generator = provider.GetRequiredService<ITextGenerator>();
    var started = DateTime.UtcNow;
    var result = await generator.GenerateAsync(Prompt, new TextGenerationOptions
    {
        MaxNewTokens = NewTokens,
        Sampling = SamplingOptions.Greedy,
        StopAtEog = false,
    });
    double seconds = (DateTime.UtcNow - started).TotalSeconds;
    Console.WriteLine($"android-check: llm {Path.GetFileName(llm)} ({seconds:F1} s): {Prompt}{result.Text}");
    json.WriteStartObject("llm");
    json.WriteString("model", Path.GetFileName(llm));
    json.WriteString("prompt", Prompt);
    json.WriteString("text", result.Text);
    json.WriteStartArray("ids");
    foreach (var token in result.Tokens)
    {
        json.WriteNumberValue(token.Id);
    }

    json.WriteEndArray();
    json.WriteNumber("seconds", seconds);
    json.WriteEndObject();
}

json.WriteStartArray("onnx");
foreach (string path in onnx)
{
    var graph = new ModelLoader(new ModelImporterCatalog([]), new ArchitectureCatalog([new OnnxGraphAdapter()]))
        .Build(new ModelSourceSet { Primary = OnnxImporter.Open(path, new OnnxImportOptions()) })
        .Graph(OnnxGraphAdapter.MainGraph);
    using var device = cpu.OpenDevice(info);
    using var compiled = CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions { SymbolBounds = new Dictionary<string, long> { [OnnxGraphAdapter.BatchSymbol] = 1 } },
    });
    var run = new RunParameters();
    run.Symbols[OnnxGraphAdapter.BatchSymbol] = 1;
    var random = new Random(1234); // seeded: the same sequence on every platform
    foreach (var input in graph.Inputs)
    {
        var data = new float[input.Shape.Elements(run.Symbols)];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (float)random.NextDouble();
        }

        compiled.SetInput<float>(input, data);
    }

    var started = DateTime.UtcNow;
    compiled.Run(run);
    var (outputName, outputValue) = graph.Outputs.First();
    var output = new float[outputValue.Shape.Elements(run.Symbols)];
    compiled.GetOutput<float>(outputName, output);
    double seconds = (DateTime.UtcNow - started).TotalSeconds;
    int best = Array.IndexOf(output, output.Max());
    Console.WriteLine($"android-check: onnx {Path.GetFileName(path)} ({seconds * 1000:F0} ms): {outputName} {outputValue.Shape}, argmax {best} = {output[best]:G6}");
    json.WriteStartObject();
    json.WriteString("model", Path.GetFileName(path));
    json.WriteString("output", outputName);
    json.WriteNumber("argmax", best);
    json.WriteNumber("seconds", seconds);
    json.WriteStartArray("values");
    foreach (float v in output.Take(4096))
    {
        json.WriteNumberValue(v);
    }

    json.WriteEndArray();
    json.WriteEndObject();
}

json.WriteEndArray();
WriteLibm(json);
json.WriteEndObject();
return 0;

// 4096 inputs per function over the ranges the kernels use (seeded: the same inputs everywhere), results as their bit patterns.
static void WriteLibm(Utf8JsonWriter json)
{
    const int Count = 4096;
    var random = new Random(1014);
    float F(double lo, double hi) => (float)(lo + (random.NextDouble() * (hi - lo)));
    double D(double lo, double hi) => lo + (random.NextDouble() * (hi - lo));
    var single = new (string Name, Func<float> Input, Func<float, float> Function)[]
    {
        ("MathF.Exp", () => F(-30, 0), MathF.Exp), // softmax: x - max
        ("MathF.Exp+", () => F(-20, 20), MathF.Exp),
        ("MathF.Log", () => F(1e-6, 100), MathF.Log),
        ("MathF.Tanh", () => F(-10, 10), MathF.Tanh),
        ("MathF.Sin", () => F(-100, 100), MathF.Sin),
        ("MathF.Cos", () => F(-100, 100), MathF.Cos),
    };
    var pairs = new (string Name, Func<double> Input, Func<double, double> Function)[]
    {
        ("Math.Exp", () => D(-30, 10), Math.Exp),
        ("Math.Log", () => D(1e-6, 100), Math.Log),
        ("Math.Sin", () => D(0, 4096), Math.Sin), // RoPE: position x inverse frequency
        ("Math.Cos", () => D(0, 4096), Math.Cos),
        ("Math.Pow", () => D(-1, 0), e => Math.Pow(100000.0, e)), // RoPE inverse frequencies
    };
    json.WriteStartObject("libm");
    foreach (var (name, input, function) in single)
    {
        json.WriteStartArray(name);
        for (int i = 0; i < Count; i++)
        {
            json.WriteNumberValue(BitConverter.SingleToUInt32Bits(function(input())));
        }

        json.WriteEndArray();
    }

    foreach (var (name, input, function) in pairs)
    {
        json.WriteStartArray(name);
        for (int i = 0; i < Count; i++)
        {
            json.WriteNumberValue(BitConverter.DoubleToInt64Bits(function(input())));
        }

        json.WriteEndArray();
    }

    json.WriteEndObject();
}
