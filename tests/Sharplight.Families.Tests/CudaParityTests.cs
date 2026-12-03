using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Greedy generation on the CUDA provider against the Vulkan provider on the same GPU: both lower the graph with the same rules and run
/// the same Slang SIMT kernels, so the logits must agree within <see cref="LogitTolerance"/> and the tokens too, except at a near tie.
/// Opt-in with <c>SHARPLIGHT_TEST_CUDA=1</c> (<c>CUDA_VISIBLE_DEVICES</c> and <c>SHARPLIGHT_VK_DEVICES</c> select the GPU); each case skips when its model is absent (under ~/models).
/// </summary>
public class CudaParityTests
{
    private const int Tokens = 32;

    /// <summary>Largest logit difference between the providers over the vocabulary at any step (measured: up to 0.0065, docs/cuda.md).</summary>
    private const float LogitTolerance = 0.02f;

    /// <summary>How far below the top logit the other provider's token may fall.</summary>
    private const float NearTieTolerance = 0.01f;

    private const string Prompt = "The capital of France is a city that, in the year 1900 and beyond, was known for many things such as art";

    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    public static TheoryData<string> Models => new()
    {
        "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf",
        "gguf/Llama-3.2-1B-Instruct/Llama-3.2-1B-Instruct-Q8_0.gguf",
        "gguf/gemma-3-1b-it/gemma-3-1b-it-Q8_0.gguf",
        "hf/Qwen3-0.6B",
    };

    [Theory, MemberData(nameof(Models))]
    public void GreedyTokensMatchVulkan(string model)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_CUDA") == "1", "the CUDA provider runs with SHARPLIGHT_TEST_CUDA=1");
        string path = Path.Combine(Home, "models", model);
        Assert.SkipUnless(File.Exists(path) || Directory.Exists(path), $"{path} not present");
        var cuda = new CudaProvider();
        var vulkan = new VulkanProvider();
        Assert.SkipUnless(cuda.CheckAvailability().IsAvailable && vulkan.CheckAvailability().IsAvailable, "needs the CUDA and the Vulkan provider");

        // Both providers run the same SIMT kernels: the features the CUDA provider does not report are switched off, and so are the
        // tensor cores and the library GEMM. Their CUDA forms (mma.sync fragments, cuBLASLt) and the Vulkan driver's cooperative
        // matrices round and order differently enough to flip near ties (Llama-3.2-1B: top-2 logits 0.0009 apart, providers 0.007,
        // a tie the SIMT kernels flip too on some GPUs);
        // the kernel suite checks them against the CPU on CUDA instead.
        var cudaFeatures = cuda.GetDevices()[0].Features;
        var disabled = new HashSet<string>(DeviceFeatures.All.Where(f => !cudaFeatures.Contains(f) && f is not (DeviceFeatures.KernelBinaries or DeviceFeatures.MemoryBudget)))
        {
            DeviceFeatures.IntDot, DeviceFeatures.MatrixF16, DeviceFeatures.MatrixBF16, DeviceFeatures.MatrixInt8, DeviceFeatures.MatrixFp8,
            DeviceFeatures.MatrixMmaLayout, DeviceFeatures.LibraryGemm,
        };
        var (expected, expectedLogits) = Run(vulkan, path, disabled, null);
        var (actual, actualLogits) = Run(cuda, path, disabled, expected);

        // The tokens fed are Vulkan's on both providers, so a flipped near tie does not derail the steps after it.
        for (int step = 0; step < expected.Length; step++)
        {
            float[] x = expectedLogits[step], y = actualLogits[step];
            float difference = 0;
            for (int i = 0; i < x.Length; i++)
            {
                // A NaN difference stays (Math.Max propagates it) and fails the assertion.
                difference = Math.Max(difference, Math.Abs(x[i] - y[i]));
            }

            Assert.True(difference <= LogitTolerance, $"step {step}: the logits of the providers differ by up to {difference:G4}");
            AssertTop("Vulkan", x, step, expected[step]);
            AssertTop("CUDA", y, step, expected[step]);
        }

        // Generation itself: the first different token must be such a near tie, whose continuations are unrelated.
        int same = expected.AsSpan().CommonPrefixLength(actual);
        if (same < expected.Length || same < actual.Length)
        {
            Assert.True(same < expected.Length && same < actual.Length, $"one provider stopped after {same} tokens: Vulkan {expected.Length}, CUDA {actual.Length}");
            AssertTop("Vulkan", expectedLogits[same], same, actual[same]);
            AssertTop("CUDA", actualLogits[same], same, actual[same]);
        }
    }

    /// <summary>Checks that <paramref name="token"/> is the top token of <paramref name="logits"/> or within <see cref="NearTieTolerance"/> of it.</summary>
    private static void AssertTop(string provider, float[] logits, int step, int token)
    {
        int top = logits.AsSpan().IndexOf(logits.Max());
        Assert.True(logits[top] - logits[token] <= NearTieTolerance,
            $"step {step}: token {token} is {logits[top] - logits[token]:G4} below the top token {top} on {provider}");
    }

    /// <summary>The greedy tokens, and the logits of each step when <paramref name="forced"/> (or those tokens) are fed after the prompt.</summary>
    private static (int[] Tokens, List<float[]> Logits) Run(IExecutionProvider provider, string path, HashSet<string> disabled, int[]? forced)
    {
        var info = provider.GetDevices().First(d => d.Kind == DeviceKind.DiscreteGpu);
        using var device = provider.OpenDevice(info);
        // The integer-dot matvec quantizes activations; it is off so that the comparison checks the provider, not that approximation.
        // kernel_binaries and memory_budget do not change the kernels and stay as they are.
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = 256,
            DisabledFeatures = disabled,
        }));
        int[] tokens;
        using (var session = model.CreateSession(WellKnown.DecodeGraph))
        {
            var generator = new Generator(session, model.Tokenizer);
            tokens = [.. generator.Generate(Prompt, new TextGenerationOptions { MaxNewTokens = Tokens, Sampling = SamplingOptions.Greedy }).Where(t => t.Id >= 0).Select(t => t.Id)];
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
