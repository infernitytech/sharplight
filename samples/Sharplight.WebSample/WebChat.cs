using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.JavaScript;
using System.Runtime.Versioning;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.WebSample;

/// <summary>
/// The JavaScript API of the browser sample (docs/web.md): the worker (wwwroot/worker.js) allocates the model's bytes in linear memory
/// (<see cref="AllocateModel"/>), copies the cached file there and exposes it as a file of the runtime's file system, then calls
/// <see cref="LoadAsync"/>, <see cref="ChatAsync"/> and <see cref="Stop"/>. Tokens go back through the <c>sharplight-web</c> module the
/// worker registers (<see cref="OnToken"/>). One model, one request at a time; the browser runtime is single-threaded. The chat runs on the
/// open engine (<see cref="LlmModel.CreateEngine"/>) with a <see cref="ModelService"/> on top: the engine keeps the conversation's KV cache
/// between turns, so a turn only prefills what is new since the last one (#2140).
/// </summary>
[SupportedOSPlatform("browser")]
internal static partial class WebChat
{
    private static ServiceProvider? s_container;
    private static ITextGenerator? s_generator;
    private static LlmModel? s_model;
    private static IGenerationEngine? s_engine;
    private static ModelService? s_service;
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
        // The text generator is only the way the DI container loads the model (it compiles nothing until its first request); the chat runs on
        // the engine: one session that keeps its context, its loop a work item of the one thread that yields between steps.
        s_model = (LlmModel)s_generator.GetService(typeof(LlmModel))!;
        s_engine = s_model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 });
        s_service = new ModelService(s_engine, new ModelServiceOptions { ModelName = s_model.Definition.Name });
        using var stream = new MemoryStream();
        using (var json = new Utf8JsonWriter(stream))
        {
            json.WriteStartObject();
            json.WriteString("name", s_model.Definition.Name);
            json.WriteString("device", deviceText);
            json.WriteBoolean("chatTemplate", s_service.HasChatTemplate);
            json.WriteNumber("loadMs", watch.ElapsedMilliseconds);
            json.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    /// <summary>
    /// Answers a conversation, streaming the answer's text (and a reasoning model's reasoning) through <see cref="OnToken"/>. The model's chat
    /// template renders the whole conversation, and the engine skips the part its session already holds from the previous turns.
    /// </summary>
    /// <param name="messagesJson">The conversation, a JSON array of <c>{"role": ..., "content": ...}</c>, ending with the user's turn.</param>
    /// <param name="maxTokens">The longest answer in tokens.</param>
    /// <param name="temperature">Sampling temperature; 0 is greedy.</param>
    /// <returns>
    /// A JSON object: prompt tokens, of them reused from the previous turns (cached), generated tokens, time to first token, decode tokens per
    /// second, whether it was stopped.
    /// </returns>
    [JSExport]
    internal static async Task<string> ChatAsync(string messagesJson, int maxTokens, double temperature)
    {
        var service = s_service ?? throw new InvalidOperationException("No model is loaded.");
        var messages = new List<ChatTurn>();
        using (var document = JsonDocument.Parse(messagesJson))
        {
            foreach (var message in document.RootElement.EnumerateArray())
            {
                messages.Add(new ChatTurn(message.GetProperty("role").GetString()!, message.GetProperty("content").GetString()));
            }
        }

        using var stop = new CancellationTokenSource();
        s_stop = stop;
        var request = new ChatRequest
        {
            Messages = messages,
            MaxTokens = maxTokens,
            Sampling = temperature <= 0 ? SamplingOptions.Greedy : new SamplingOptions { Temperature = (float)temperature },
        };
        var watch = Stopwatch.StartNew();
        double firstTokenMs = 0;
        bool first = true;
        GenerationUsage usage = default;
        FinishReason? finish = null;
        Exception? failure = null;
        try
        {
            // The engine runs each step as its own work item and waits for a timer between steps, so the worker's event loop (and a Stop
            // message) gets a turn between tokens.
            var run = service.Submit(request, stop.Token);
            await foreach (var e in run.ReadAllAsync(CancellationToken.None))
            {
                string? text = e.Text ?? e.Reasoning;
                if (!string.IsNullOrEmpty(text))
                {
                    if (first)
                    {
                        firstTokenMs = watch.Elapsed.TotalMilliseconds;
                        first = false;
                    }

                    OnToken(text);
                }

                if (e.Finish is { } reason)
                {
                    finish = reason;
                    usage = e.Usage ?? default;
                    failure = e.Failure;
                }
            }
        }
        finally
        {
            s_stop = null;
        }

        if (finish == FinishReason.Error)
        {
            throw failure ?? new InvalidOperationException("The answer failed.");
        }

        int generated = usage.CompletionTokens;
        double decodeSeconds = (watch.Elapsed.TotalMilliseconds - firstTokenMs) / 1000;
        using var stream = new MemoryStream();
        using (var json = new Utf8JsonWriter(stream))
        {
            json.WriteStartObject();
            json.WriteNumber("promptTokens", usage.PromptTokens);
            json.WriteNumber("cachedTokens", usage.CachedTokens);
            json.WriteNumber("tokens", generated);
            json.WriteNumber("firstTokenMs", Math.Round(firstTokenMs));
            json.WriteNumber("decodeTokensPerSecond", generated > 1 && decodeSeconds > 0 ? Math.Round((generated - 1) / decodeSeconds, 2) : 0);
            json.WriteBoolean("stopped", finish == FinishReason.Cancelled);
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
        // The engine does not own the model: it goes first.
        s_service = null;
        s_engine?.Dispose();
        s_engine = null;
        s_generator = null;
        s_model = null;
        s_container?.Dispose();
        s_container = null;
    }
}
