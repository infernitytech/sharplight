using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Extensions.AI.Tests;

/// <summary>
/// The chat client over a masked-diffusion model (the tiny random Dream GGUF written by the Families tests' <c>tools/convert_tiny_gguf.py</c>):
/// the backend is the diffusion one and streams what <see cref="TextDiffusionGenerator"/> produces for the same prompt.
/// </summary>
public class DiffusionBackendTests
{
    private static readonly string Path = System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "models", "gguf", "tiny-random-dream-f32.gguf");

    [Fact]
    public async Task ChatClientPicksDiffusionBackendAndMatchesGenerator()
    {
        Assert.SkipUnless(File.Exists(Path), $"model not found: {Path}");
        var cpu = new CpuProvider();
        using var device = cpu.OpenDevice(cpu.GetDevices()[0]);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64, MaxBatchTokens = 64 }, cancellationToken: TestContext.Current.CancellationToken));
        var options = new TextGenerationOptions { MaxTokens = 16, StopAtEog = false, TextDiffusion = new TextDiffusionOptions { Steps = 8 } };
        const string prompt = "The quick brown fox";

        string expected;
        using (var generator = model.CreateTextDiffusionGenerator())
        {
            expected = model.Tokenizer.Decode(generator.Generate(model.Tokenizer.Encode(prompt, addSpecial: false, parseSpecial: true), options));
        }

        using var client = new SharplightChatClient(model);
        var backend = Assert.IsType<DiffusionGenerationBackend>(client.Backend);
        var result = new TextGenerationBackendResult();
        var text = new System.Text.StringBuilder();
        await foreach (var piece in backend.GenerateAsync(new TextGenerationBackendRequest { Prompt = prompt, Options = options }, result, TestContext.Current.CancellationToken))
        {
            text.Append(piece);
        }

        Assert.Equal(expected, text.ToString());
        Assert.Equal(16, result.GeneratedTokens);
        Assert.True(result.ReachedTokenLimit);
        Assert.Equal(64, backend.ContextLength);
    }
}
