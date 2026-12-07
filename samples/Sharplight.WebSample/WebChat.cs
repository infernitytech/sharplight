using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.JavaScript;
using System.Runtime.Versioning;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.WebSample;

/// <summary>
/// The JavaScript API of the browser sample (docs/web.md): the worker (wwwroot/worker.js) allocates the model's bytes in linear memory
/// (<see cref="AllocateModel"/>), copies the cached file there and exposes it as a file of the runtime's file system, then calls
/// <see cref="LoadAsync"/>, <see cref="ChatAsync"/> and <see cref="Stop"/>. Tokens go back through the <c>sharplight-web</c> module the
/// worker registers (<see cref="OnToken"/>). One model, one request at a time; the browser runtime is single-threaded.
/// </summary>
[SupportedOSPlatform("browser")]
internal static partial class WebChat
{
    private static ServiceProvider? s_container;
    private static ITextGenerator? s_generator;
    private static LlmModel? s_model;
    private static ChatTemplate? s_template;
    private static CancellationTokenSource? s_stop;
    private static readonly List<nint> s_buffers = [];

    /// <summary>
    /// Allocates <paramref name="bytes"/> of linear memory (64-byte aligned) for a model file and returns its address. The worker copies the
    /// file there and points a file node's contents at it, so the GGUF importer's memory mapping uses these bytes without a second copy.
    /// Freed by <see cref="Unload"/>.
    /// </summary>
    /// <param name="bytes">The file size.</param>
    /// <returns>The address, as a JavaScript number.</returns>
    [JSExport]
    [return: JSMarshalAs<JSType.Number>]
    internal static long AllocateModel([JSMarshalAs<JSType.Number>] long bytes)
    {
        if (bytes <= 0 || bytes > uint.MaxValue)
        {
            throw new ArgumentOutOfRangeException(nameof(bytes), bytes, "A wasm32 model file must be between 1 byte and 4 GiB.");
        }

        nint pointer;
        unsafe
        {
            pointer = (nint)NativeMemory.AlignedAlloc((nuint)(ulong)bytes, 64);
        }

        s_buffers.Add(pointer);
        return (long)(ulong)(nuint)pointer;
    }

    /// <summary>Loads the GGUF chat model at <paramref name="path"/> (a file of the runtime's file system) on the CPU provider.</summary>
    /// <param name="path">The model file.</param>
    /// <param name="contextLength">Context length in tokens (prompt + answer).</param>
    /// <returns>A JSON object: model name, device, whether the model has a chat template, load time in milliseconds.</returns>
    [JSExport]
    internal static async Task<string> LoadAsync(string path, int contextLength)
    {
        DisposeModel();
        await Task.Yield();  // the worker posts its status before the load blocks the thread
        var watch = Stopwatch.StartNew();
        string deviceText = "";
        var services = new ServiceCollection()
            .AddSharplightTasks()
            .AddGgufImporter()
            .AddSharplightArchitectures()
            .AddCpuProvider()
            .AddTextGenerator(o =>
            {
                o.ModelPath = path;
                o.ContextLength = contextLength;
            });
        services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<ITextGenerator>())
            .Configure<ExecutionProviderCatalog>((o, providers) =>
            {
                var provider = providers.Discover().First(d => d.Availability.IsAvailable).Provider;
                var device = provider.GetDevices()[0];
                deviceText = device.Name + " (" + string.Join(", ", device.Capabilities.Select(c => $"{c.Key}={c.Value}")) + ")";
                o.Devices = [new DeviceSlot { Device = provider.OpenDevice(device) }];
            });
        s_container = services.BuildServiceProvider();
        s_generator = s_container.GetRequiredService<ITextGenerator>();
        s_model = (LlmModel)s_generator.GetService(typeof(LlmModel))!;
        var tokenizer = s_model.Tokenizer;
        s_template = s_model.ChatTemplate is { } source
            ? new ChatTemplate(source, tokenizer.BosId is int bos ? tokenizer.TokenString(bos) : null,
                tokenizer.EosId is int eos ? tokenizer.TokenString(eos) : null)
            : null;
        using var stream = new MemoryStream();
        using (var json = new Utf8JsonWriter(stream))
        {
            json.WriteStartObject();
            json.WriteString("name", s_model.Definition.Name);
            json.WriteString("device", deviceText);
            json.WriteBoolean("chatTemplate", s_template is not null);
            json.WriteNumber("loadMs", watch.ElapsedMilliseconds);
            json.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    /// <summary>
    /// Answers a conversation, streaming the answer's text through <see cref="OnToken"/>. Each call renders the whole conversation through the
    /// model's chat template and starts from an empty context (the text generator keeps no state between requests).
    /// </summary>
    /// <param name="messagesJson">The conversation, a JSON array of <c>{"role": ..., "content": ...}</c>, ending with the user's turn.</param>
    /// <param name="maxTokens">The longest answer in tokens.</param>
    /// <param name="temperature">Sampling temperature; 0 is greedy.</param>
    /// <returns>A JSON object: prompt tokens, generated tokens, time to first token, decode tokens per second, whether it was stopped.</returns>
    [JSExport]
    internal static async Task<string> ChatAsync(string messagesJson, int maxTokens, double temperature)
    {
        var generator = s_generator ?? throw new InvalidOperationException("No model is loaded.");
        var messages = new List<ChatMessage>();
        using (var document = JsonDocument.Parse(messagesJson))
        {
            foreach (var message in document.RootElement.EnumerateArray())
            {
                messages.Add(new ChatMessage(message.GetProperty("role").GetString()!, message.GetProperty("content").GetString()));
            }
        }

        string prompt = s_template is { } template
            ? template.Render(messages, addGenerationPrompt: true)
            : string.Join("\n", messages.Select(m => m.Content)) + "\n";
        int promptTokens = s_model!.Tokenizer.Encode(prompt).Length;
        using var stop = new CancellationTokenSource();
        s_stop = stop;
        var options = new TextGenerationOptions
        {
            MaxTokens = maxTokens,
            Sampling = temperature <= 0 ? SamplingOptions.Greedy : new SamplingOptions { Temperature = (float)temperature },
        };
        var watch = Stopwatch.StartNew();
        double firstTokenMs = 0;
        int generated = 0;
        bool stopped = false;
        try
        {
            // The generator runs each step as its own work item, so the worker's event loop (and a Stop message) gets a turn between tokens.
            await foreach (var token in generator.GenerateStreamingAsync(prompt, options, stop.Token))
            {
                if (generated++ == 0)
                {
                    firstTokenMs = watch.Elapsed.TotalMilliseconds;
                }

                OnToken(token.Text);
            }
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested)
        {
            stopped = true;
        }
        finally
        {
            s_stop = null;
        }

        double decodeSeconds = (watch.Elapsed.TotalMilliseconds - firstTokenMs) / 1000;
        using var stream = new MemoryStream();
        using (var json = new Utf8JsonWriter(stream))
        {
            json.WriteStartObject();
            json.WriteNumber("promptTokens", promptTokens);
            json.WriteNumber("tokens", generated);
            json.WriteNumber("firstTokenMs", Math.Round(firstTokenMs));
            json.WriteNumber("decodeTokensPerSecond", generated > 1 && decodeSeconds > 0 ? Math.Round((generated - 1) / decodeSeconds, 2) : 0);
            json.WriteBoolean("stopped", stopped);
            json.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    /// <summary>Stops the running answer after the step in progress.</summary>
    [JSExport]
    internal static void Stop() => s_stop?.Cancel();

    /// <summary>Unloads the model and frees the memory of <see cref="AllocateModel"/>; the worker removes the file node first.</summary>
    [JSExport]
    internal static void Unload()
    {
        DisposeModel();
        foreach (nint buffer in s_buffers)
        {
            unsafe
            {
                NativeMemory.AlignedFree((void*)buffer);
            }
        }

        s_buffers.Clear();
    }

    /// <summary>Hands a piece of the answer to the worker, which posts it to the page.</summary>
    /// <param name="text">The text of one token (may be empty, or part of a character the next token completes).</param>
    [JSImport("onToken", "sharplight-web")]
    internal static partial void OnToken(string text);

    private static void DisposeModel()
    {
        s_generator = null;
        s_model = null;
        s_template = null;
        s_container?.Dispose();
        s_container = null;
    }
}
