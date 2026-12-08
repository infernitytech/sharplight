using System.Text.Json;
using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Masked-diffusion models (Dream, LLaDA) behind the chat-model loader of the serving host (the open sequential engine): the reference prompt
/// reproduces the transformers reference of <c>tools/mk_tiny_diffusion.py</c>. Requests denoised together by the continuous-batching engine
/// are Sharplight Server's tests (#1947).
/// </summary>
public class DiffusionServingTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>The chat-model loader of the serving host loads a diffusion model; completions match the reference.</summary>
    [Fact]
    public async Task Loader_Serves_Completions()
    {
        var (path, reference) = Locate("hf/tiny-random-llada");
        var (prompt, expected, options) = Reference(reference);
        using var device = OpenDevice(false);
        var loader = new LlmChatModelLoader(TestHost.Loader, "llada", path, new LlmLoadOptions { Devices = [new DeviceSlot { Device = device }], ContextLength = 64, MaxBatchTokens = 64 },
            new ChatModelOptions());
        var ct = TestContext.Current.CancellationToken;
        using var prepared = loader.Prepare(ct);
        Assert.True(prepared.Requirements.Sum(r => r.Bytes) > 0);
        using var loaded = prepared.Load(null, TestContext.Current.CancellationToken);
        var chat = Assert.IsType<ChatModelInstance>(loaded);
        var request = new CompletionRequest { PromptTokens = prompt, MaxTokens = options.MaxTokens, StopAtEog = false, TextDiffusion = options.TextDiffusion, N = 2 };
        var result = await chat.Service.Submit(request, ct).CompleteAsync(ct);
        Assert.Equal(2, result.Choices.Count);
        foreach (var choice in result.Choices)
        {
            Assert.Null(choice.Failure);
            Assert.Equal(chat.Engine.Tokenizer.Decode(expected), choice.Text);
        }

        // A schedule that does not fit the span is rejected up front.
        var bad = new CompletionRequest { PromptTokens = prompt, MaxTokens = 10, TextDiffusion = new TextDiffusionOptions { BlockLength = 4, Steps = 3 } };
        var error = Assert.Throws<EngineException>(() => chat.Service.Submit(bad, ct));
        Assert.Equal("invalid_request", error.Code);
    }

    private static (string Path, string Reference) Locate(string model)
    {
        string path = Path.Combine(Home, "models", model);
        string name = Path.GetFileName(model).Replace("-f32.gguf", "", StringComparison.Ordinal);
        string reference = Path.Combine(Home, "models", "hf", name, "reference_diffusion.json");
        Assert.SkipUnless((File.Exists(path) || Directory.Exists(path)) && File.Exists(reference), $"{path} or its reference not present");
        return (path, reference);
    }

    private static (int[] Prompt, int[] Ids, TextGenerationOptions Options) Reference(string file)
    {
        using var json = JsonDocument.Parse(File.ReadAllText(file));
        var r = json.RootElement;
        var options = new TextGenerationOptions
        {
            MaxTokens = r.GetProperty("span").GetInt32(),
            StopAtEog = false,
            TextDiffusion = new TextDiffusionOptions
            {
                Steps = r.GetProperty("steps").GetInt32(),
                BlockLength = r.GetProperty("block_length").GetInt32(),
                Eps = r.GetProperty("eps").GetSingle(),
            },
        };
        return ([.. r.GetProperty("prompt").EnumerateArray().Select(e => e.GetInt32())], [.. r.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())], options);
    }

    private static IComputeDevice OpenDevice(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        var p = new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, "Vulkan is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, "no Vulkan device");
        return p.OpenDevice(dev!);
    }
}
