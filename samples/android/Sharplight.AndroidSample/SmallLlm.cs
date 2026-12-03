using System.Diagnostics;
using System.Text;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Runtime;

namespace Sharplight.AndroidSample;

/// <summary>
/// The LLM part of the sample: SmolLM2-135M-Instruct (GGUF) on the CPU device through <see cref="ITextGenerator"/>, one question at a
/// time in SmolLM2's ChatML format, streamed token by token.
/// </summary>
internal sealed class SmallLlm : IAsyncDisposable
{
    private const string SystemPrompt = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

    private readonly ServiceProvider services;
    private readonly ITextGenerator generator;

    /// <summary>Loads the model.</summary>
    /// <param name="cpu">The CPU provider.</param>
    /// <param name="info">The CPU device.</param>
    /// <param name="path">The GGUF file.</param>
    public SmallLlm(CpuProvider cpu, DeviceInfo info, string path)
    {
        var watch = Stopwatch.StartNew();
        services = new ServiceCollection()
            .AddCpuProvider()
            .AddSharplightArchitectures()
            .AddGgufImporter()
            .AddSharplightTasks()
            .AddTextGenerator((o, _) =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = cpu.OpenDevice(info) }];
            })
            .BuildServiceProvider();
        generator = services.GetRequiredService<ITextGenerator>();
        LoadTime = watch.Elapsed;
    }

    /// <summary>The time the service setup took (the model itself loads on the first question).</summary>
    public TimeSpan LoadTime { get; }

    /// <summary>Answers a question greedily.</summary>
    /// <param name="question">The user's message.</param>
    /// <param name="maxNewTokens">The longest reply in tokens.</param>
    /// <param name="onText">Receives each new piece of text (on the calling thread's pool thread).</param>
    /// <param name="cancellationToken">Stops generation between tokens.</param>
    /// <returns>The reply and its speed.</returns>
    public async Task<ChatReply> AskAsync(string question, int maxNewTokens, Action<string> onText, CancellationToken cancellationToken = default)
    {
        string prompt = $"<|im_start|>system\n{SystemPrompt}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n";
        var options = new TextGenerationOptions { MaxNewTokens = maxNewTokens, Sampling = SamplingOptions.Greedy };
        var text = new StringBuilder();
        var ids = new List<int>();
        var watch = Stopwatch.StartNew();
        TimeSpan first = TimeSpan.Zero;
        await foreach (var token in generator.GenerateStreamingAsync(prompt, options, cancellationToken))
        {
            if (token.Id >= 0)
            {
                if (ids.Count == 0)
                {
                    first = watch.Elapsed;
                }

                ids.Add(token.Id);
            }

            if (token.Text.Length > 0)
            {
                text.Append(token.Text);
                onText(token.Text);
            }
        }

        double decodeSeconds = (watch.Elapsed - first).TotalSeconds;
        double tokensPerSecond = ids.Count > 1 && decodeSeconds > 0 ? (ids.Count - 1) / decodeSeconds : 0;
        return new ChatReply(text.ToString(), ids, first, tokensPerSecond);
    }

    /// <inheritdoc/>
    public ValueTask DisposeAsync() => services.DisposeAsync();
}
