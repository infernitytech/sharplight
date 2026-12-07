using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.WebGpu.Tests;

/// <summary>
/// A real LLM on the WebGPU provider: SmolLM2-135M (Q8_0 GGUF) generates greedily on the WebGPU device (the fallback adapter unless
/// <c>SHARPLIGHT_WEBGPU_TEST_GPU=1</c>) and on the CPU, and the logits of every step agree within <see cref="LogitTolerance"/>; the tokens
/// agree too, except at a near tie. Skipped without the model or a WebGPU library.
/// </summary>
/// <remarks>
/// The GPU kernels quantize differently from the CPU's: the Vulkan provider on the same lavapipe adapter is 0.89 away from the CPU at
/// the prompt step and the WebGPU provider within 0.003 of Vulkan there, so the tolerance covers the GPU kernels, not WebGPU.
/// </remarks>
public sealed class WebGpuLlmTests
{
    private const int Tokens = 16;

    private const float LogitTolerance = 1.0f;

    private const float NearTieTolerance = 0.1f;

    private const string Prompt = "The capital of France is a city that, in the year 1900 and beyond, was known for";

    private static readonly string s_model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "SmolLM2-135M", "SmolLM2-135M.Q8_0.gguf");

    private static readonly Lazy<ServiceProvider> s_services = new(() => SharplightDefaults.CreateServiceProvider());

    [Fact]
    public void GreedyGenerationMatchesTheCpu()
    {
        Assert.SkipUnless(File.Exists(s_model), $"{s_model} is missing");
        var webGpu = new WebGpuProvider(new WebGpuProviderOptions { ForceFallbackAdapter = !WebGpuInteropTests.UseGpu });
        var availability = webGpu.CheckAvailability();
        Assert.SkipUnless(availability.IsAvailable, "WebGPU: " + availability.Reason);
        var cpu = new CpuProvider();

        var (expected, expectedLogits) = Run(cpu, null);
        var (actual, actualLogits) = Run(webGpu, expected);
        TestContext.Current.SendDiagnosticMessage($"CPU: {string.Join(' ', expected)}\nWebGPU: {string.Join(' ', actual)}");

        for (int step = 0; step < expectedLogits.Count; step++)
        {
            float[] x = expectedLogits[step], y = actualLogits[step];
            float difference = 0;
            for (int i = 0; i < x.Length; i++)
            {
                difference = Math.Max(difference, Math.Abs(x[i] - y[i]));
            }

            Assert.True(difference <= LogitTolerance, $"step {step}: the logits differ by up to {difference:G4}");
            AssertTop("WebGPU", y, step, expected[step]);
        }

        int same = expected.AsSpan().CommonPrefixLength(actual);
        if (same < expected.Length)
        {
            AssertTop("CPU", expectedLogits[same], same, actual[same]);
        }
    }

    private static void AssertTop(string provider, float[] logits, int step, int token)
    {
        int top = logits.AsSpan().IndexOf(logits.Max());
        Assert.True(logits[top] - logits[token] <= NearTieTolerance,
            $"step {step}: token {token} is {logits[top] - logits[token]:G4} below the top token {top} on {provider}");
    }

    private static (int[] Tokens, List<float[]> Logits) Run(IExecutionProvider provider, int[]? forced)
    {
        var info = provider.GetDevices()[0];
        using var device = provider.OpenDevice(info);
        var loader = s_services.Value.GetRequiredService<ModelLoader>();
        using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions
        {
            ModelPath = s_model,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 256,
            MaxBatchTokens = 64,
        }));
        int[] tokens;
        using (var session = model.CreateSession(WellKnown.DecodeGraph))
        {
            var generator = new Generator(session, model.Tokenizer);
            tokens = [.. generator.Generate(Prompt, new TextGenerationOptions { MaxTokens = Tokens, Sampling = SamplingOptions.Greedy }).Where(t => t.Id >= 0).Select(t => t.Id)];
        }

        using var teacherForced = model.CreateSession(WellKnown.DecodeGraph);
        var logits = new List<float[]> { teacherForced.Process(model.Tokenizer.Encode(Prompt, addSpecial: true, parseSpecial: true)).ToArray() };
        foreach (int id in (forced ?? tokens).SkipLast(1))
        {
            logits.Add(teacherForced.Process([id]).ToArray());
        }

        return (tokens, logits);
    }
}
