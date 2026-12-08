using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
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
        var collection = CreateServices(services).AddTextGenerator(o =>
        {
            o.ModelPath = modelPath;
            o.ContextLength = ContextLength;
            o.MaxBatchTokens = BatchTokens;
        });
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

    /// <summary>
    /// The logits of every generation step with <paramref name="forced"/> as the generated tokens (teacher forcing, as <c>WebGpuLlmTests</c>
    /// does): step 0 is the prompt, step i follows forced token i-1; one step per forced token. Runs a one-slot
    /// <see cref="IBatchDecoder"/> directly (the engine needs threads, which single-threaded WebAssembly lacks).
    /// </summary>
    /// <param name="services">Registers the model importers and the provider on top of the task services.</param>
    /// <param name="device">Opens the device to load on (called on a thread-pool thread, disposed afterwards).</param>
    /// <param name="modelPath">The model.</param>
    /// <param name="forced">The tokens to feed.</param>
    /// <returns>The logits of each step.</returns>
    public static async Task<float[][]> TeacherForcedLogitsAsync(Action<IServiceCollection> services, Func<ExecutionProviderCatalog, IComputeDevice> device,
        string modelPath, IReadOnlyList<int> forced)
    {
        await using var container = CreateServices(services).BuildServiceProvider();
        var loader = container.GetRequiredService<ModelLoader>();
        var providers = container.GetRequiredService<ExecutionProviderCatalog>();
        return await Task.Run(() =>
        {
            using var opened = device(providers);
            using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions
            {
                ModelPath = modelPath,
                Devices = [new DeviceSlot { Device = opened }],
                ContextLength = ContextLength,
                MaxBatchTokens = BatchTokens,
            }));
            using var decoder = model.CreateBatchDecoder();
            var logits = new float[forced.Count][];
            for (int step = 0; step < logits.Length; step++)
            {
                int[] input = step == 0 ? model.Tokenizer.Encode(Prompt, addSpecial: true, parseSpecial: true) : [forced[step - 1]];
                // The decoder's logits are a borrowed view, valid until its next step.
                logits[step] = decoder.Step([new SequenceInput(0, input)])[0].ToArray();
            }

            return logits;
        });
    }

    /// <summary>Writes logits steps as <c>int32 steps, int32 vocabulary, float32 values</c> (little endian).</summary>
    /// <param name="path">The file.</param>
    /// <param name="logits">The steps, all of one length.</param>
    public static void WriteLogits(string path, float[][] logits)
    {
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write(logits.Length);
        writer.Write(logits.Length == 0 ? 0 : logits[0].Length);
        foreach (float[] step in logits)
        {
            writer.Write(MemoryMarshal.AsBytes(step.AsSpan()));
        }
    }

    /// <summary>Reads a file of <see cref="WriteLogits"/>.</summary>
    /// <param name="path">The file.</param>
    /// <returns>The steps.</returns>
    public static float[][] ReadLogits(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        var logits = new float[reader.ReadInt32()][];
        int vocabulary = reader.ReadInt32();
        for (int step = 0; step < logits.Length; step++)
        {
            logits[step] = new float[vocabulary];
            reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(logits[step].AsSpan()));
        }

        return logits;
    }

    private static IServiceCollection CreateServices(Action<IServiceCollection> services)
    {
        var collection = new ServiceCollection()
            .AddSharplightTasks()
            .AddSharplightArchitectures()
            .AddPackageImporter();
        services(collection);
        return collection;
    }
}
